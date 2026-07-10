import os
import time
import glob
import requests
import numpy as np
import librosa
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Inisialisasi FastAPI
app = FastAPI(
    title="Audio Deepfake Detector Backend",
    description="FastAPI Backend untuk klasifikasi audio menggunakan model CNN (Keras/TFLite)",
    version="1.0.0"
)

# PENTING: Aktifkan CORS agar Flutter Web dapat memanggil API ini tanpa diblokir browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Ganti dengan origin spesifik jika dideploy ke produksi
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables untuk model dan konfigurasinya
model_type = None  # 'tflite' atau 'keras'
interpreter = None  # untuk TFLite
keras_model = None  # untuk Keras
expected_input_shape = None  # Bentuk input yang diharapkan model (misal: [1, 128, 128, 1])

def load_any_model():
    """
    Mencari file model di folder backend secara otomatis.
    Mendukung .tflite (prioritas utama karena ringan) dan .keras/.h5 (Keras).
    """
    global model_type, interpreter, keras_model, expected_input_shape
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Cari TFLite model terlebih dahulu
    tflite_files = glob.glob(os.path.join(current_dir, "*.tflite"))
    if tflite_files:
        model_path = tflite_files[0]
        try:
            # Gunakan tflite-runtime jika ada, jika tidak gunakan tensorflow.lite
            try:
                import tflite_runtime.interpreter as tflite
            except ImportError:
                from tensorflow import lite as tflite
                
            interpreter = tflite.Interpreter(model_path=model_path)
            interpreter.allocate_tensors()
            
            # Ambil detail input model
            input_details = interpreter.get_input_details()
            expected_input_shape = input_details[0]['shape']
            
            model_type = 'tflite'
            print(f"✅ Berhasil memuat model TFLite dari: {os.path.basename(model_path)}")
            print(f"   Shape input yang diharapkan model: {expected_input_shape}")
            return
        except Exception as e:
            print(f"❌ Gagal memuat model TFLite: {str(e)}")

    # 2. Cari Keras model (.keras atau .h5)
    keras_files = glob.glob(os.path.join(current_dir, "*.keras")) + glob.glob(os.path.join(current_dir, "*.h5"))
    if keras_files:
        model_path = keras_files[0]
        try:
            import tensorflow as tf
            keras_model = tf.keras.models.load_model(model_path)
            expected_input_shape = keras_model.input_shape
            
            model_type = 'keras'
            print(f"✅ Berhasil memuat model Keras dari: {os.path.basename(model_path)}")
            print(f"   Shape input yang diharapkan model: {expected_input_shape}")
            return
        except Exception as e:
            print(f"❌ Gagal memuat model Keras: {str(e)}")
            
    print("⚠️ Peringatan: Tidak ada file model (.tflite atau .keras) yang ditemukan di folder backend.")
    print("   Silakan salin file model Anda ke folder ini terlebih dahulu.")

@app.on_event("startup")
def startup_event():
    load_any_model()

class AudioPayload(BaseModel):
    file_url: str
    file_name: str

def preprocess_segment(y_segment, target_shape):
    """
    Mengubah segmen audio 4 detik menjadi Mel-Spectrogram, normalisasi,
    dan menyesuaikan dimensinya agar pas dengan input model CNN.
    """
    # 1. Hitung Mel-spectrogram
    mel_spec = librosa.feature.melspectrogram(y=y_segment, sr=16000, n_mels=128, fmax=8000)
    
    # Konversi ke skala log/decibel (dB)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # 2. Ambil bentuk dimensi target dari model CNN
    if len(target_shape) >= 3:
        target_height = target_shape[1]
        target_width = target_shape[2]
        target_channels = target_shape[3] if len(target_shape) == 4 else 1
    else:
        target_height = 128
        target_width = 128
        target_channels = 1

    current_height, current_width = mel_spec_db.shape
    
    # Resizing menggunakan interpolasi zoom dari scipy
    from scipy.ndimage import zoom
    zoom_y = target_height / current_height
    zoom_x = target_width / current_width
    resized_mel = zoom(mel_spec_db, (zoom_y, zoom_x), order=1)
    
    # Normalisasi Min-Max ke range [0, 1]
    min_val = np.min(resized_mel)
    max_val = np.max(resized_mel)
    if max_val - min_val > 0:
        normalized_mel = (resized_mel - min_val) / (max_val - min_val)
    else:
        normalized_mel = resized_mel
        
    # Replikasi channel jika model membutuhkan 3 channel (RGB)
    if target_channels == 3:
        channel_data = np.stack([normalized_mel, normalized_mel, normalized_mel], axis=-1)
    elif target_channels == 1:
        channel_data = normalized_mel[:, :, np.newaxis]
    else:
        channel_data = normalized_mel

    final_input = channel_data.reshape(1, target_height, target_width, target_channels)
    return final_input.astype(np.float32)

def load_audio_file(file_path, target_sr=16000):
    """
    Membaca audio dari berbagai berkas (MP4, MPEG, MP3, M4A, OGG, WAV, dll.)
    menggunakan PyAV (jika terinstall) atau librosa (sebagai fallback).
    """
    try:
        import av
        print("🎙️ Membaca audio menggunakan PyAV (Decoder Terintegrasi)...")
        with av.open(file_path) as container:
            audio_stream = next((s for s in container.streams if s.type == 'audio'), None)
            if audio_stream is None:
                raise Exception("Tidak ditemukan stream audio di dalam berkas.")
                
            resampler = av.AudioResampler(
                format='fltp',  # float planar
                layout='mono',
                rate=target_sr,
            )
            
            audio_data = []
            for frame in container.decode(audio_stream):
                resampled_frames = resampler.resample(frame)
                for f in resampled_frames:
                    audio_data.append(f.to_ndarray())
                    
            # Flush resampler
            flushed_frames = resampler.resample(None)
            for f in flushed_frames:
                audio_data.append(f.to_ndarray())
                
            if not audio_data:
                raise Exception("Gagal mendecode frame audio.")
                
            y = np.concatenate(audio_data, axis=1).reshape(-1)
            return y, target_sr
    except Exception as e:
        print(f"⚠️ PyAV gagal/tidak tersedia ({str(e)}). Menggunakan fallback librosa...")
        import librosa
        y, sr = librosa.load(file_path, sr=target_sr, mono=True)
        return y, sr

@app.post("/detect")
async def detect_audio(payload: AudioPayload):
    global model_type, interpreter, keras_model, expected_input_shape
    
    if model_type is None:
        load_any_model()
        if model_type is None:
            raise HTTPException(
                status_code=500, 
                detail="Model CNN (.tflite/.keras) tidak ditemukan atau gagal dimuat di backend."
            )
            
    temp_file_path = f"temp_{payload.file_name}"
    
    try:
        # 1. Unduh berkas audio/video dari Supabase Storage
        print(f"📥 Mengunduh berkas: {payload.file_name}")
        response = requests.get(payload.file_url, timeout=30)
        if response.status_code != 200:
            raise Exception(f"Gagal mengunduh berkas. HTTP Status: {response.status_code}")
                
        with open(temp_file_path, "wb") as f:
            f.write(response.content)
            
        # 2. Load Audio menggunakan decoder terintegrasi PyAV (mendukung MP4, MPEG, dll.)
        print("🎵 Loading audio (Resample 16kHz, Mono, & Ekstraksi)...")
        try:
            y, sr = load_audio_file(temp_file_path, target_sr=16000)
        except Exception as load_err:
            raise Exception(
                f"Gagal membaca file audio/video. Format file tidak didukung "
                f"atau file rusak. Detail error: {str(load_err)}"
            )

        # 3. Normalisasi Audio Mentah (Peak Normalization)
        if len(y) > 0:
            print("🔊 Menjalankan Normalisasi Audio...")
            y = y / (np.max(np.abs(y)) + 1e-9)
        else:
            raise Exception("File audio kosong.")

        # 4. Voice Activity Detection (VAD) menggunakan pemotongan daerah hening librosa
        print("🎙️ Melakukan Voice Activity Detection (VAD) untuk menghapus keheningan...")
        intervals = librosa.effects.split(y, top_db=30)
        if len(intervals) > 0:
            y_vad = np.concatenate([y[start:end] for start, end in intervals])
        else:
            y_vad = y

        # 5. Segmentasi 4 Detik (64.000 sampel pada 16kHz)
        segment_length = 64000
        segments = []
        
        if len(y_vad) < segment_length:
            # Jika audio hening/terlalu pendek, lakukan padding dengan zero ke 4 detik
            padded = np.zeros(segment_length, dtype=np.float32)
            padded[:len(y_vad)] = y_vad
            segments.append(padded)
        else:
            # Bagi menjadi potongan-potongan segmen 4 detik
            for i in range(0, len(y_vad), segment_length):
                chunk = y_vad[i:i+segment_length]
                if len(chunk) < segment_length:
                    # Pad segmen terakhir jika kurang dari 4 detik
                    padded = np.zeros(segment_length, dtype=np.float32)
                    padded[:len(chunk)] = chunk
                    segments.append(padded)
                else:
                    segments.append(chunk)

        print(f"✂️ Audio dibagi menjadi {len(segments)} segmen (masing-masing 4 detik).")

        # 6. Jalankan Inference untuk Setiap Segmen
        inference_start_time = time.time()
        ai_segments_count = 0
        human_segments_count = 0
        ai_segment_indices = []  # Menyimpan indeks segmen yang terdeteksi AI
        confidence_scores = []

        print(f"🧠 Menjalankan Inference CNN menggunakan model {model_type.upper()}...")
        for idx, seg in enumerate(segments):
            # Preprocessing segmen ke Mel-spectrogram
            input_data = preprocess_segment(seg, expected_input_shape)
            
            # Run inference
            if model_type == 'tflite':
                input_details = interpreter.get_input_details()
                output_details = interpreter.get_output_details()
                
                interpreter.set_tensor(input_details[0]['index'], input_data)
                interpreter.invoke()
                output_data = interpreter.get_tensor(output_details[0]['index'])[0]
            else:  # Keras
                output_data = keras_model.predict(input_data)[0]

            # Tentukan hasil klasifikasi segmen
            seg_prediction = "Unknown"
            seg_score = 0.0

            if len(output_data) == 1 or isinstance(output_data, float) or np.isscalar(output_data):
                # Sigmoid output
                score = float(output_data[0] if hasattr(output_data, '__len__') else output_data)
                if score > 0.5:
                    seg_prediction = "AI"
                    seg_score = score
                else:
                    seg_prediction = "Human"
                    seg_score = 1.0 - score
            else:
                # Softmax output: [prob_human, prob_ai]
                class_idx = int(np.argmax(output_data))
                score = float(output_data[class_idx])
                if class_idx == 1:
                    seg_prediction = "AI"
                    seg_score = score
                else:
                    seg_prediction = "Human"
                    seg_score = score

            if seg_prediction == "AI":
                ai_segments_count += 1
                ai_segment_indices.append(idx)  # Simpan indeks segmen AI (0-based)
            else:
                human_segments_count += 1
                
            confidence_scores.append(seg_score)
            print(f"   └─ Segmen {idx+1}: {seg_prediction} (Confidence: {seg_score*100:.2f}%)")

        # 7. Tentukan Prediksi Akhir secara Mayoritas (Majority Vote) atau Rata-rata
        final_prediction = "AI" if ai_segments_count >= human_segments_count else "Human"
        final_confidence = float(np.mean(confidence_scores))

        # Hitung waktu inference
        inference_end_time = time.time()
        inference_time_ms = int((inference_end_time - inference_start_time) * 1000)

        # Hapus file sementara
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
            
        print(f"📊 Hasil Akhir Deteksi: {final_prediction} (Confidence: {final_confidence * 100:.2f}%)")
        print(f"   Segmen AI: {ai_segments_count}, Segmen Human: {human_segments_count}")
        print(f"   Segmen AI terdeteksi di indeks: {ai_segment_indices}")
        print(f"   ⏱️ Waktu Inference: {inference_time_ms}ms")
        
        return {
            "prediction": final_prediction,
            "confidence": final_confidence,
            "ai_segments": ai_segments_count,
            "human_segments": human_segments_count,
            "ai_segment_indices": ai_segment_indices,
            "total_segments": len(segments),
            "inference_time_ms": inference_time_ms
        }
        
    except Exception as e:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        print(f"❌ Error saat pemrosesan inference: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Inference Error: {str(e)}")

# Jalankan server secara lokal menggunakan command:
# uvicorn main:app --host 0.0.0.0 --port 8000 --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

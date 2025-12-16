from pydub import AudioSegment, silence, effects
import ffmpeg
import speech_recognition as sr
from deep_translator import GoogleTranslator
import os
from gtts import gTTS

def convert_mp4_to_wav(video_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    base = os.path.splitext(os.path.basename(video_path))[0]
    out_path = os.path.join(output_dir, f"{base}.wav")

    (
        ffmpeg
        .input(video_path)
        .output(
            out_path,
            ac=1,
            ar=16000,
            format="wav"
        )
        .run(overwrite_output=True, quiet=True)
    )

    return out_path

def detect_non_silent_regions(wav_path, silence_thresh=-60):
    if isinstance(wav_path, AudioSegment):
        audio = wav_path
    else:
        audio = AudioSegment.from_wav(wav_path)

    silent = silence.detect_silence(
        audio,
        silence_thresh=silence_thresh
    )

    silent = [(s / 1000.0, e / 1000.0) for s, e in silent]

    non_silent = []
    prev = 0.0
    duration = len(audio) / 1000.0

    for s, e in silent:
        if s > prev:
            non_silent.append((prev, s))
        prev = e

    if prev < duration:
        non_silent.append((prev, duration))

    return non_silent

def transcribe_audio(wav_chunk, lang):
    r = sr.Recognizer()
    with sr.AudioFile(wav_chunk) as src:
        audio = r.record(src)
    return r.recognize_google(audio, language=f"{lang}-IN")

def translate_text_file(input_text, dest_language, src_lang):
    try:
        # detected_lang = src_lang 
        # if(detect_language != src_language):
        #         detected_lang = detect_language(input_text)

        translated = GoogleTranslator(source=src_lang, target=dest_language).translate(input_text)
        print(translated)
        return translated, src_lang
    except Exception as e:
        print(f"An error occurred: {e}")
    return "", ""

def text_to_speech_from_text(
    text,
    lang='bn',
    amplitude_change=8,          
    pitch_change=-15,            
    slow_speed=False,            
    tld='co.in',                
    eq_boost_low=150            
):
    tts = gTTS(text=text, lang=lang, slow=slow_speed, tld=tld)
    
    temp_audio_path = os.path.join("processed", "temp_output.mp3")
    os.makedirs(os.path.dirname(temp_audio_path), exist_ok=True)
    tts.save(temp_audio_path)

    # Load and process audio
    audio = AudioSegment.from_file(temp_audio_path)
    
    # Apply volume boost
    audio = audio + amplitude_change
    
    # Pitch shifting with formant preservation
    if pitch_change != 0:
        new_sample_rate = int(audio.frame_rate * (2.0 ** (pitch_change / 12.0)))
        audio = audio._spawn(audio.raw_data, overrides={'frame_rate': new_sample_rate})
        audio = audio.set_frame_rate(44100)
    
    # Apply low-frequency EQ boost
    if eq_boost_low:
        audio = audio.low_pass_filter(eq_boost_low) + 2
    
    # Normalize volume to prevent clipping
    audio = effects.normalize(audio)
    
    output_file_path = os.path.join("processed", "translated_output.mp3")
    audio.export(output_file_path, format="mp3", bitrate="192k")
    
    # Clean temporary file
    if os.path.exists(temp_audio_path):
        os.remove(temp_audio_path)
        
    return output_file_path

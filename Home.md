Welcome to the Duolingo-Language-Conversation wiki!

!pip install SpeechRecognition pyaudio transformers torch gTTS googletrans==4.0.0-rc1

import speech_recognition as sr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from gtts import gTTS
import IPython.display as ipd
from googletrans import Translator

print("Loading AI...")
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")
translator = Translator()
print("✅ Ready!")

r = sr.Recognizer()
language = "auto"

while True:
   try:
       with sr.Microphone() as source:
           print("\n🎙 Speak now (or say 'stop' to exit)...")
           audio = r.listen(source)
       user_input = r.recognize_google(audio, language=language)
       detected_lang = translator.detect(user_input).lang
       print(f"🗣 You ({detected_lang}):", user_input)
       if user_input.lower() in ["stop", "exit", "quit"]:
           print("👋 Chat ended.")
           break
       if detected_lang != "en":
           user_input = translator.translate(user_input, src=detected_lang, dest="en").text
           print("🔄 Translated to English:", user_input)
       input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors="pt")
       chat_history_ids = model.generate(
           input_ids,
           max_length=1000,
           pad_token_id=tokenizer.eos_token_id,
           do_sample=True,
           top_k=50,
           top_p=0.95
       )
       bot_reply = tokenizer.decode(chat_history_ids[:, input_ids.shape[-1]:][0], skip_special_tokens=True)
       print("🤖 Bot (English):", bot_reply)
       if detected_lang != "en":
           bot_reply = translator.translate(bot_reply, src="en", dest=detected_lang).text
           print(f"🔄 Translated to {detected_lang}:", bot_reply)
       tts = gTTS(text=bot_reply, lang=detected_lang)
       tts.save("reply.mp3")
       ipd.display(ipd.Audio("reply.mp3", autoplay=True))
   except sr.UnknownValueError:
       print("❌ Sorry, I didn't catch that.")
   except Exception as e:
       print("❌ Error:", str(e))
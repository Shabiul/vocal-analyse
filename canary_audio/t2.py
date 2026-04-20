from transformers import pipeline



model_name = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"



print(f"Initiating download for {model_name}...")

print("This might take a minute depending on your connection. It will be cached locally.")



# Calling the pipeline automatically downloads the model and tokenizer to the local cache

classifier = pipeline(

    "audio-classification", 

    model=model_name

)



print("\nSuccess! The model weights and configs are now downloaded and cached.")

print("Your system is ready for offline inference.")

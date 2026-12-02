# Everyday ASL practice
Sign one word per capture: hello, bye, yes, no, please, thank you, water, drink, hungry or food. The pretrained classifier ranks all 250 classes. The app accepts its first choice only when it belongs to this list and passes both score thresholds. The default minimum score is 70% with full tracking, 77.5% with 75% of frames tracked and 85% with half tracked. Below half, capture is rejected. These thresholds are heuristic. Scores are uncalibrated. Decide and accident are outside the vocabulary.

## Run
Use Python 3.11, install requirements.txt, and run `streamlit run streamlit_app.py`. For Streamlit Community Cloud, extract the GitHub ZIP at the repository root and select streamlit_app.py and Python 3.11. The model is bundled and runs on the server CPU. Webcam captures use the existing Streamlit connection. Open the HTTPS app directly and allow browser camera access. Each capture sends 30 frames for recognition. No STUN or TURN settings are required.

Start the webcam, click Capture one sign, and sign after the countdown. Keep your upper body and hands visible. For uploads, choose the time where the sign starts. Both modes process up to 30 frames. The graph consumes 543 xyz landmarks per frame in face, left hand, pose, right hand order, with NaNs for missing points.

## Model credit
The [Hugging Face release](https://huggingface.co/sign/kaggle-asl-signs-1st-place/tree/d831c2f58cefbc5110dfbb91cc8e6eb516b4ccfc) distributes the [Kaggle first-place solution](https://www.kaggle.com/code/hoyso48/1st-place-solution-inference) and its label map under an MIT license tag. No retraining or external inference API is required.

## Webcam evaluation
Record five fresh attempts per practice sign. For each, record the intended word, displayed word or rejection, and mode. Tally correct, wrong and rejected counts separately per sign. This requires 50 real signing attempts; automated tests exercise the software only.

Accepted words play through the browser using the ten bundled English recordings. Read recognized signs aloud is enabled by default. Use the audio player if your browser requires a click, or turn automatic speech off in the sidebar. Rejected attempts stay silent.

Open **Watch a sign demonstration** and choose a practice word to see its signed movement. The embedded YouTube examples require internet access. The Food example opens at the Eat/Food chapter.

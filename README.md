# DecodeLabs machine learning internship

Four Python projects from my DecodeLabs internship. Each directory includes the implementation and a sample input, output, or screenshot.

| Project | What to look for |
| --- | --- |
| [Rule-based chatbot](Project-1-Rule-Based-Chatbot/) | A dictionary maps normalised input to replies. An unknown phrase triggers a fallback. |
| [Iris classification](Project-2-Classification/) | A five-neighbour classifier with training-set scaling and a stratified 80/20 split. The script prints the confusion matrix and per-class results. |
| [Tech stack recommender](Project-3-Recommendation-System/) | Enter skills to rank roles by TF-IDF cosine similarity and see which skills overlap or are missing. |
| [OCR on scanned images](Project-4-Image-Text-Recognition/) | Compare six preprocessing and segmentation combinations, then inspect the extracted words and their boxes on the scan. |

## Try a project

From the repository root, run the chatbot's scripted conversation with Python alone.

```sh
python Project-1-Rule-Based-Chatbot/chatbot.py --test
```

For the recommender, run the following in a Python virtual environment.

```sh
cd Project-3-Recommendation-System
python -m pip install -r requirements.txt
python recommend.py --skills "Python, SQL, Machine Learning" --top 3
```

The classifier and OCR project each provide their own requirements file. OCR also needs the Tesseract executable and the language data for the scan. [Sample OCR output](Project-4-Image-Text-Recognition/output/output_image.jpg) · [License](LICENSE)

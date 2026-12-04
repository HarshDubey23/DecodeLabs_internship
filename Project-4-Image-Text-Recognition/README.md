# Extract text from a scanned image

The pipeline enlarges an image, normalises contrast, and tries Otsu and adaptive thresholding with three Tesseract page-segmentation modes each. It keeps the combination with the most words above the confidence threshold. The default threshold is 40. Use `--threshold 80` to reproduce the stricter gate in the assignment.

## Run the bundled sample

Install the Tesseract executable and English language data. Put the executable on your PATH or set `TESSERACT_CMD` to its full path. Run these commands from this directory.

```sh
python -m pip install -r requirements.txt
python app.py
```

The default image is [sample1.png](input_images/sample1.png). To process a different scan, pass `--image path/to/image.png`. For a Portuguese and English scan, install both language packs and pass `--lang por+eng`.

Open the [annotated scan](output/output_image.jpg) to see the accepted words and bounding boxes. Each run also writes [extracted text](output/detected_text.txt) and the [preprocessed image](output/debug_preprocessed.jpg) used by the winning strategy.

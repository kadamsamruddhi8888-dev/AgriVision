# AgriVision – Bilingual Smart Farming Prototype

A Streamlit prototype with 14 navigation sections and English/Marathi interface.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Important implementation notes
- The leaf scanner accepts and previews images, but does not make disease predictions until a compatible trained model and class mapping are integrated.
- Weather and live mandi prices are not connected in this starter.
- Voice assistant currently accepts text; speech recognition and generated spoken responses require a speech/AI service.
- Soil, crop and fertilizer guidance is educational and should be validated against local agricultural recommendations.
- Some existing project materials describe CNN while the review presentation describes a ViT + ML direction. Confirm the actual model pipeline before final technical claims.

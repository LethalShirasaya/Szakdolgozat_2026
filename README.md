# Kvantitatív keretrendszer egzotikus derivatívák árazására és fedezésére szentimentelemzés alkalmazásával

Kvantitatív Python-keretrendszer és webalkalmazás BRC derivatívák árazására, valamint FinGPT hírszentimenttel támogatott dinamikus fedezésére.

- **Szerző:** Katona Máté (Gazdaságinformatikus BSc)
- **Intézmény:** Szegedi Tudományegyetem, Természettudományi és Informatikai Kar, Számítógépes Optimalizálás Tanszék
- **Témavezető:** Dr. London András
- **Év:** 2026


## Főbb funkciók

1. **BRC-árazás és strukturálás (`Standard`, `Autocallable`, `Issuer Callable`)**
   - 30 legjelentősebb amerikai részvényből álló univerzum (2022–2025), 1–3 eszközös worst-of kosarak.
   - Korrelált Monte Carlo-szimuláció folytonossági korrekcióval és put skew-val korrigált implikált volatilitással.
   - ThetaData API opciós láncokhoz és put skew kalibrációhoz (a teljes 2022–2025-ös opciós adathalmaz nincs előre gyorsítótárazva a nagyszámú API-kérés miatt; ThetaData API kulcs hiányában a rendszer automatikusan VRP-korrigált / realizált volatilitásra áll vissza).
2. **Másodpiaci életciklus és görögök**
   - Napi értékelés, korlátáttörés és korai visszahívás kezelése.
   - Főbb görögök ($\Delta, \Gamma, \nu, \Theta$, Vanna), spot × IV stresszmátrix és csúcsstressz-nap azonosítása.
3. **Kibocsátói dinamikus fedezés (Black–Scholes vs. FinGPT)**
   - Önfinanszírozó replikációs portfólió kamat-, osztalék- és tranzakciósköltség-elszámolással.
   - Lokális FinGP- modellel előre kiértékelt napi hírszentiment, kereskedésmentes sávval és korlátközeli (Super-Delta) védelemmel.
   - 5(+1) fedezési stratégia összehasonlítása (fedezetlen, klasszikus BSM delta, FinGPT konzervatív / kiegyensúlyozott / agresszív).
4. **Interaktív webalkalmazás és portfóliókönyv (`app.py`)**
   - 4 modult: strukturálás, életciklus-elemzés, stratégiák visszatesztelése és több szerződésből álló portfóliókönyv részvényenkénti nettósítással.


## Főbb eredmények (60 szerződéses portfólió, 10 bps)

2022–2025, 1 000 USD névérték/szerződés

| Stratégia | Átlag nettó PnL ($) | Medián nettó PnL ($) | Átlag TC ($) | Átlag max DD ($) | 95% CVaR ($) | Nyerés BS ellen (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Fedezetlen | −101,86 | −113,62 | 0,00 | −232,02 | −251,15 | 15,0% |
| Black–Scholes Δ | −10,85 | −7,06 | 8,06 | −32,94 | −116,39 | — |
| FinGPT konzervatív | −4,50 | −3,80 | 4,08 | −30,10 | −111,89 | 73,3% |
| FinGPT kiegyensúlyozott | −6,69 | −3,06 | 4,79 | −29,81 | −111,72 | 68,3% |
| FinGPT bővített (kiegy.) | −6,83 | −5,22 | 4,90 | −29,76 | −112,05 | 75,0% |
| FinGPT agresszív | −8,06 | −5,07 | 5,85 | −30,44 | −112,72 | 71,7% |


## Futtatás

1. git clone https://github.com/LethalShirasaya/Szakdolgozat_2026
2. cd Szakdolgozat_2026

3. python -m venv .venv
4. .venv\Scripts\Activate.ps1 (Windows)
   - source .venv/bin/activate (Linux)

6. pip install -r requirements.txt
7. streamlit run app.py


## Opcionális komponensek

- **Opciós láncok és put skew (ThetaData Python API, ajánlott):** Aktív `thetadata` Python API kapcsolat mellett a rendszer le tudja kérni az opciós láncokat; ennek hiányában automatikusan a VRP-vel korrigált, illetve realizált volatilitási közelítést használja.
- **Új hírek osztályozása lokális FinGPT-vel (nem szükséges):** Új hírek letöltéséhez és pontozásához telepítsd a `llama-cpp-python` csomagot (lásd `requirements.txt`), add meg benne a Hugging Face *Read* tokenedet (`HF_TOKEN`), majd futtasd a `scripts/build_fingpt_sentiment.py` szkriptet.

Az opcionális komponensek használatához hozz létre egy .env fájlt a projektmappa gyökerében, és add hozzá az alábbiakat:
- THETADATA_API_KEY="[ThetaData API kulcs Options Standard hozzáféréssel]"
- FINGPT_GGUF_REPO="second-state/FinGPT-MT-Llama-3-8B-LoRA-GGUF"
- FINGPT_GGUF_FILE="FinGPT-MT-Llama-3-8B-LoRA-Q4_K_M.gguf"
- HF_TOKEN="[Hugging Face token olvasási jogosultsággal]"


## Adatforrások

1. Yahoo Finance(yfinance): részvényárfolyamok, osztalékok és kamatráta
2. ThetaData API: opciós implikált volatilitás (LEAPS / put skew)
3. Pénzügyi hírek - Hugging Face:
   - Brianferrell787/financial-news-multisource
   - m-ric/financial-news-2024
   - defeatbeta/yahoo-finance-data
4. Szentimentmodell:
   - 4-bites FinGPT modell: https://huggingface.co/second-state/FinGPT-MT-Llama-3-8B-LoRA-GGUF/blob/main/FinGPT-MT-Llama-3-8B-LoRA-Q4_K_M.gguf
   - llama-cpp_python: https://github.com/abetlen/llama-cpp-python


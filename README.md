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
| Fedezetlen | −122,51 | −119,51 | 0,00 | -238,19 | −347,91 | 15,0% |
| Black–Scholes Δ | −33,39 | −16,55 | 7,27 | -47,54 | −166,15 | — |
| FinGPT konzervatív | −27,55 | −14,09 | 3,54 | -45,90 | −165,62 | 75,0% |
| FinGPT kiegyensúlyozott | −29,38 | −14,59 | 4,17 | -44,90 | −158,11 | 75,0% |
| FinGPT gazdag (kiegy.) | −29,49 | −13,95 | 4,26 | -44,85 | −158,59 | 80,0% |
| FinGPT agresszív | −30,54 | −15,21 | 5,13 | -45,05 | −158,25 | 75,0% |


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


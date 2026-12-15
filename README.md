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
   - ThetaData API opciós láncokhoz (amennyiben offline, volatilitási kockázati prémium alapú visszaeséssel).
2. **Másodpiaci életciklus és görögök**
   - Napi értékelés, korlátáttörés és korai visszahívás kezelése.
   - Főbb görögök ($\Delta, \Gamma, \nu, \Theta$, Vanna), spot × IV stresszmátrix és csúcsstressz-nap azonosítása.
3. **Kibocsátói dinamikus fedezés (Black–Scholes vs. FinGPT)**
   - Önfinanszírozó replikációs portfólió kamat-, osztalék- és tranzakciósköltség-elszámolással.
   - Lokális FinGP- modellel előre kiértékelt napi hírszentiment, kereskedésmentes sávval és korlátközeli (Super-Delta) védelemmel.
   - 5(+1) fedezési stratégia összehasonlítása (fedezetlen, klasszikus BSM delta, FinGPT konzervatív / kiegyensúlyozott / agresszív).
4. **Interaktív webalkalmazás és portfóliókönyv (`app.py`)**
   - 4 modult: strukturálás, életciklus-elemzés, stratégiák visszatesztelése és több szerződésből álló portfóliókönyv részvényenkénti nettósítással.

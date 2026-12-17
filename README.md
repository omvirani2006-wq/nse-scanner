# NSE Momentum Scanner (Angel One SmartAPI)

## Setup (ek j var)
1. https://smartapi.angelone.in par API key banavo. Angel One ma TOTP enable karo.
2. Aa folder ne tamara GitHub ma **PRIVATE** repo ma upload karo.
3. https://share.streamlit.io par GitHub thi login -> New app -> tamaro private repo -> main file: app.py -> Deploy.
4. Phone Chrome ma link kholo -> 3 dots -> "Add to Home screen". Home screen par app icon aavse.

## Roj nu use
App kholo -> API Key, Client Code, PIN, aaj no TOTP -> Login -> "Full scan karo".
Details kyay save thati nathi.

## Features
Market bias (global + India + FII/DII + VIX), sector strength, technical, news sentiment,
fundamentals, options (PCR / OI support-resistance / ATM premium), risk management
(per-trade + daily loss limit + max trades) ane final CALL / PUT / NO TRADE plan.

## Data sources ane limits
- Angel One: price candles, option premium, OI.
- Yahoo Finance: global, VIX, sector index, fundamentals. NSE website: FII/DII. Google News: headlines.
- Yahoo / NSE / Google unofficial chhe; kyarek block ke fail thay. Tyare te part "n/a" aave ane score ma gano nahi.
- News sentiment keyword-based chhe (simple). Option premium levels approximate chhe.
- Pehli var scan ma scrip list download thay chhe - 1-2 min lage. Pachhi cache thay.

## Safety
- Repo PRIVATE rakho. API key / PIN kyarey code ma ke GitHub ma na lakho.
- App orders nathi mukati. Pehla 1-2 hafta paper trading karo.

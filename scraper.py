import requests
import pandas as pd
import time
import datetime

stock_ticker = 'RELIANCE.NS'
interval = '30m'             
period_days = 30             

end_time = int(time.time())
start_time = int((datetime.datetime.now() - datetime.timedelta(days=period_days)).timestamp())

url = f"https://query1.finance.yahoo.com/v8/finance/chart/{stock_ticker}"

params = {
    "period1": str(start_time),
    "period2": str(end_time),
    "interval": interval,
    "events": "history"
}

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}

print(f"Fetching data for {stock_ticker}...")
response = requests.get(url, headers=headers, params=params)

if response.status_code == 200:
    print("Data fetched successfully!")
    data = response.json()

    timestamps = data['chart']['result'][0]['timestamp']
    ohlc = data['chart']['result'][0]['indicators']['quote'][0]
    volumes = ohlc['volume']
    opens = ohlc['open']
    highs = ohlc['high']
    lows = ohlc['low']
    closes = ohlc['close']

    df = pd.DataFrame({
        'Timestamp': pd.to_datetime(timestamps, unit='s').tz_localize('utc').tz_convert('Asia/Kolkata'),
        'Open': opens,
        'High': highs,
        'Low': lows,
        'Close': closes,
        'Volume': volumes
    })
    
    df.dropna(inplace=True)

    file_name = f'{stock_ticker}_{interval}_data.csv'
    df.to_csv(file_name, index=False)
    
    print(f"Data saved to {file_name}")
    print("\nFirst 5 rows of the data:")
    print(df.head())

else:
    print(f"Failed to fetch data. Status Code: {response.status_code}")
    print("Error Message:", response.text)
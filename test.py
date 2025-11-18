import requests

url = 'http://localhost:9696/predict'


patient =  {
  "age": 58,
  "sex": "m",
  "chestpaintype": "asy",
  "restingbp": 114,
  "cholesterol": 318,
  "fastingbs": "low",
  "restingecg": "st",
  "maxhr": 140,
  "exerciseangina": "n",
  "oldpeak": 4.4,
  "st_slope": "down"
}

response = requests.post(url, json=patient)

predictions = response.json() 
print(predictions)

if predictions['heartdisease']:
    print('Patient is at risk or has heart disease')
else:
    print('Patient is normal')



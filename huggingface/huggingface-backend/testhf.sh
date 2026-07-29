curl -X POST \
  https://gangjun-airticket.hf.space/predict \
  -H "accept: application/json" \
  -H "Content-Type: application/json" \
  -d '{
    "airline": "SpiceJet",
    "sourcecity": "Delhi",
    "destinationcity": "Mumbai",
    "departuretime": "Morning",
    "arrivaltime": "Night",
    "stops": "zero",
    "class": "Economy",
    "duration": 2.17,
    "daysleft": 1
  }'

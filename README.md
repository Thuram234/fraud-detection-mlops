# fraud-detection-mlops
Détection de fraude bancaire — pipeline MLOps complet
<<<<<<< amelioration-cors

## Configuration CORS

L'API autorise par défaut les frontends locaux aux adresses `localhost` et `127.0.0.1`, sur les ports `3000` et `5173`.

Pour autoriser un frontend déployé, définissez `CORS_ORIGINS` avec une liste d'origines séparées par des virgules, sans chemin d'URL :

```powershell
$env:CORS_ORIGINS = "[https://mon-frontend.example.com](https://mon-frontend.example.com)"
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Plusieurs origines peuvent être renseignées, par exemple :

```powershell
$env:CORS_ORIGINS = "https://mon-frontend.example.com,http://localhost:5173"
```
=======
Equipe :
* 1781 H-F / RAZAFINDRASATA Nico Philibert Papin / IG gr02 / PapinPhilibertpapin-dev .
>>>>>>> main

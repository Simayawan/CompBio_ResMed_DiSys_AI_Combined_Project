To Use the preprocessing code restore the "raw" folder in data, name it simply "raw" and then put in the Phenotype and Gene Expression dataset there

needed datasets
1. Gene expression RNAseq → IlluminaHiSeq (n=1,218); And
2. phenotype → Phenotypes (n=1,247)

3. Link: https://xenabrowser.net/datapages/?cohort=TCGA%20Breast%20Cancer%20(BRCA)&removeHub=https%3A%2F%2Fxena.treehouse.gi.ucsc.edu%3A443

## Prerequisites
**Docker Desktop** with Docker Compose (`docker compose`)
**Python 3.12+** with a local virtual environment (`.venv`) for Locust load testing and Jupyter notebooks
**Git** synced with `origin/main`

## Processing the data
1. Don't forget to restore the raw folder in data
2. Run preprocessing.ipynb
3. Run PCA.ipynb

## Running the Web app
Copy and paste this in your terminal

''' cd "C:\<Your file path>\<What you named your folder when you downloaded this repository>\Application"

docker compose up --build -d

docker compose ps '''

Open ''' http://localhost:8080/ ''' to see the website

### Shutting down once done

''' cd "C:\<Your file path>\<What you named your folder when you downloaded this repository>\Application"

docker compose down '''

## Health Check
For health check, open ''' http://localhost:8080/health '''

## Load Testing
Copy and Paste
''' cd "C:\<Your file path>\<What you named your folder when you downloaded this repository>\Application"

locust -f locust\locustfile.py --host http://localhost:8080 '''

Open ''' http://localhost:8089 '''

## Running CNN experiment
to run the CNN ai model, place a copy of the processed data and phenotype data in the same folder as the CNN program. choose the file based on the labeling on its name: (CNN_PCA, means that this is an unweighted CNN with the use of PCA proccessed data).




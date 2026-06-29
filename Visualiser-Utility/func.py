import time
import datetime
import os
import matplotlib
from fastapi import FastAPI

app = FastAPI()

@app.get("/")
async def root():
    return {"message": "Hello world"}

data = -1
mode = ''
type = ''
model = ''
def choose_data():
    global data, model
    data = int(input("Choose which datafile to use : "))
    file = open(f"/dataset{data}.txt", "r", encoding="utf8").read()
    if data == 2:
        file = file.splitlines()
    
    mode = input("Choose learning mode : ")
    if mode == 'Supervised':
        x = int(input("Choose between : 1. Classification 2. Regression "))
        if x == 1:
            type = 'classif'
        else:
            type = 'regr'
        
        model = 'MLP'

    if mode == 'Self-supervised':
        type = None
        x = int(input("Choose between : 1. MLP 2. Decoder-only transformer "))
        if x == 1:
            model = 'MLP'
        else:
            model = 'Transf'

    if mode == 'Unsupervised':
        type = None
        model = None

def load_logs():
    delimiter = ["-" for _ in range(50)]
    
    for i in delimiter:
        print(i, end="")
    print()
    
    print(f"{'Console Log':^50}")
    
    for i in delimiter:
        print(i, end="")
    print()

    print(f"App start time : {datetime.datetime.now()}")
    
    ts = time.perf_counter()
    print("Loading app")

    choose_data()

    tf = time.perf_counter()
    print(f"Loaded in : {tf - ts:.4f} seconds")

load_logs()

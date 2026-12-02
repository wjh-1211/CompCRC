import json
import csv
from pathlib import Path


_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SERVICE_INFO_PATH = _REPOSITORY_ROOT / "config" / "serviceinfo.json"

def help():
    print("Welcome to use FrugalGPT!")
    print("FrugalGPT currently support the following methods")
    print("LLMCascade, and LLMforAll!")
    return 

def getservicename(configpath=None):
    if configpath is None:
        configpath = _DEFAULT_SERVICE_INFO_PATH
    with open(configpath, encoding="utf-8") as config_file:
        service = json.load(config_file)
    names = [provider + "/" + name for provider in service.keys() for name in service[provider]]
    return names

def formatdata(data, prefix):
    for i in range(len(data)):
        data[i][0]=prefix+data[i][0]
    return data

def loadcsvdata(filename):
    # Initialize an empty list to store the data
    data = []

    # Open the file in read mode
    with open(filename, "r") as csvfile:
        reader = csv.reader(csvfile)
        # Iterate over each row in the CSV file
        for row in reader:
            # Append the row as a list to the data list
            data.append(row)
    return data        

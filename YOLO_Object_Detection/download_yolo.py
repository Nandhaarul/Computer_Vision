import requests

url = "https://pjreddie.com/media/files/yolov3.weights"
response = requests.get(url, stream=True)

with open("yolov3.weights", "wb") as f:
    for chunk in response.iter_content(chunk_size=8192):
        if chunk:
            f.write(chunk)

print("Download complete: yolov3.weights")

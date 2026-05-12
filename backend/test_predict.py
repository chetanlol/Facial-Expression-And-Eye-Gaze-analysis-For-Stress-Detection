import requests
import numpy as np
import cv2
import os

URL = "http://127.0.0.1:5001/predict"

def make_test_image(path):
    img = np.full((224,224,3), 128, dtype=np.uint8)
    cv2.putText(img, 'TEST', (30,120), cv2.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 3)
    cv2.imwrite(path, img)

def main():
    img_path = os.path.join(os.path.dirname(__file__), 'temp_test.png')
    make_test_image(img_path)

    files = {'image': open(img_path, 'rb')}
    data = {'hr': '75', 'sys': '122', 'dia': '78'}

    try:
        resp = requests.post(URL, files=files, data=data, timeout=10)
        print('Status code:', resp.status_code)
        try:
            print('JSON:', resp.json())
        except Exception:
            print('Response text:', resp.text)
    except Exception as e:
        print('Request failed:', e)

if __name__ == '__main__':
    main()

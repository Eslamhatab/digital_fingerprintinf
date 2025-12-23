import cv2
import os
from flask import Flask, render_template, request

app = Flask(__name__)

# دالة مقارنة البصمات - لاحظ المسافات في الأسطر التالية
def verify_fingerprint(img_path1, img_path2):
    # كل هذا الكود مزاح لليمين لأنه داخل الدالة
    img1 = cv2.imread(img_path1, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(img_path2, cv2.IMREAD_GRAYSCALE)

    if img1 is None or img2 is None:
        return 0

    sift = cv2.SIFT_create()
    keypoints_1, descriptors_1 = sift.detectAndCompute(img1, None)
    keypoints_2, descriptors_2 = sift.detectAndCompute(img2, None)

    if descriptors_1 is None or descriptors_2 is None:
        return 0

    index_params = dict(algorithm=1, trees=10)
    search_params = dict()
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(descriptors_1, descriptors_2, k=2)

    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    return len(good_matches)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file1' not in request.files or 'file2' not in request.files:
            return "يرجى رفع ملفين"
            
        file1 = request.files['file1']
        file2 = request.files['file2']
        
        path1 = "temp1.jp"
        path2 = "temp2.jp"
        file1.save(path1)
        file2.save(path2)

        score = verify_fingerprint(path1, path2)
        
        threshold = 100
        result = "متطابقة ✅" if score > threshold else "غير متطابقة ❌"
        
        return render_template('index.html', score=score, result=result)
    
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
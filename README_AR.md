# Smart Facial Emotion Recognition — مشروع أمير النهائي

مشروع واحد يربط المواد الثلاث:
1. **Digital Image Processing (DIP):** تحويل رمادي، إزالة ضوضاء، تحسين التباين، تحديد الوجه، وعرض مراحل المعالجة.
2. **Pattern Recognition (PR):** استخراج HOG ثم التصنيف باستخدام Linear SVM وKNN.
3. **Neural Networks (NN):** شبكة CNN مدرّبة على FER-2013 باستخدام PyTorch.

## محتويات المشروع
- `data/train` و`data/test`: الداتا الأصلية التي أرسلها أمير، بعد فك الضغط.
- `src/train_cnn.py`: تدريب CNN مع تقسيم Validation من مجلد train فقط.
- `src/train_classical.py`: تدريب HOG + SVM وKNN.
- `src/predict.py`: تحميل الموديل وإجراء التنبؤ.
- `app.py`: واجهة Streamlit لرفع صورة ومقارنة الموديلات وعرض خطوات DIP.
- `webcam.py`: تجربة كاميرا مباشرة.
- `src/evaluate.py`: تقييم نهائي وإنشاء تقرير وConfusion Matrix.
- `outputs`: نتائج التدريب والتقييم (تُنشأ عند التشغيل).
- `models`: النماذج المدربة (تُنشأ عند التدريب).

## مهم قبل التشغيل
**لم أضع موديلًا مدربًا مسبقًا أو Accuracy مصطنعة.** ملفات النماذج تُنشأ على جهازك بعد التدريب باستخدام RTX 3060. لا يصح الادعاء أن المشروع يحقق رقم دقة قبل تشغيل الاختبار على test الحقيقي.

## 1) البرامج المطلوبة
- Windows 10/11
- VS Code
- Python 3.11 (موصى به لهذه البيئة؛ يمكن إبقاء Python 3.13 مثبتًا بجانبه)
- تعريف NVIDIA حديث لكارت RTX 3060
- اتصال إنترنت أثناء تثبيت المكتبات أول مرة
- مساحة فارغة 5–8 GB تقريبًا للبيئة والمكتبات والنتائج

لا تحتاج إلى تثبيت CUDA Toolkit يدويًا غالبًا؛ عجلة PyTorch التي تدعم CUDA تأتي بمكتبات التشغيل اللازمة. يلزم تعريف NVIDIA مناسب.

## 2) تجهيز VS Code
افتح مجلد `Smart_Emotion_Recognition_FINAL` نفسه في VS Code، ثم افتح Terminal > New Terminal ونفّذ الأوامر بالترتيب.

### إنشاء بيئة افتراضية
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```
إذا منع PowerShell تفعيل البيئة:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### تثبيت المكتبات الأساسية
```powershell
pip install -r requirements.txt
```

### تثبيت PyTorch مع CUDA
الأمر التالي يستخدم CUDA 12.8 wheel. إذا لم يكن متوافقًا مع تعريف NVIDIA عندك، افتح صفحة PyTorch الرسمية واختر Windows + Pip + Python + CUDA المناسب:
https://pytorch.org/get-started/locally/
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### اختبار كارت الشاشة
```powershell
python check_environment.py
```
المطلوب أن ترى `CUDA available: True` واسم NVIDIA RTX 3060. إذا ظهرت False، لا تبدأ التدريب قبل إصلاح تثبيت PyTorch/تعريف NVIDIA؛ يمكن للتطبيق العمل CPU لكنه أبطأ.

## 3) تدريب CNN (الموديل الأساسي)
ابدأ بهذا الأمر:
```powershell
python src/train_cnn.py --epochs 45 --batch-size 128
```
- استخدم `--batch-size 64` إذا ظهر CUDA out of memory.
- التدريب يستخدم مجلد `train` فقط، ويقتطع منه Validation داخليًا.
- مجلد `test` يظل محجوبًا عن التدريب ويستخدم للتقييم النهائي فقط.
- يوجد Early Stopping وحفظ أفضل نسخة حسب Validation Macro-F1.
- سيحفظ أفضل موديل في `models/emotion_cnn.pth`.

للتجربة السريعة فقط:
```powershell
python src/train_cnn.py --epochs 3 --batch-size 128
```
لا تستخدم نتيجة التجربة السريعة باعتبارها النتيجة النهائية.

## 4) تدريب Pattern Recognition
بعد CNN:
```powershell
python src/train_classical.py
```
يستخرج HOG features، ثم StandardScaler وPCA (96 مكوّنًا) لتقليل الأبعاد، وبعدها يدرب Linear SVM وKNN على عينة ثابتة من 9,000 صورة تدريب. الاختبار يستخدم صور test كلها، ويُذكر حجم العينة في التقرير.

## 5) التقييم النهائي
```powershell
python src/evaluate.py
```
ينشئ:
- `outputs/final_metrics.json`
- `outputs/classification_report.txt`
- `outputs/confusion_matrix_cnn.png`
- `outputs/training_curves.png` (إذا كان سجل التدريب موجودًا)

## 6) تشغيل الواجهة
```powershell
streamlit run app.py
```
ستفتح الواجهة في المتصفح. ارفع صورة وجه واضحة أو استخدم التقاط صورة بالكاميرا. اختر CNN أو SVM أو KNN إذا كان الموديل متوفرًا. تبويب DIP يعرض الصورة الأصلية ومراحل المعالجة.

## 7) تشغيل الكاميرا الحية
في Terminal منفصل:
```powershell
python webcam.py
```
اضغط `q` للخروج. الكاميرا تحتاج إذن الوصول من Windows. الكشف باستخدام Haar Cascade قد لا يحدد الوجه في كل الإضاءات والزوايا.

## منهجية التقييم والنزاهة العلمية
- الداتا تحتوي على 28,709 صورة تدريب و7,178 صورة اختبار وفق هيكل الأرشيف المستلم.
- الاختبار النهائي لا يدخل في التدريب ولا اختيار الـ hyperparameters.
- Accuracy ليست مضمونة مسبقًا؛ FER-2013 صعبة وغير متوازنة بين الفئات.
- اعرض Accuracy وMacro-F1 وConfusion Matrix معًا، لأن Accuracy وحدها قد تخفي ضعف فئة `disgust`.
- النموذج يصنف **تعبيرات الوجه المرئية** ولا يقرأ المشاعر الحقيقية أو الحالة النفسية للشخص.


## المرحلة الأولى الجديدة: توحيد معالجة الصور (Preprocessing)

تم توحيد المسار الذي يجهز الصور للتدريب والتنبؤ. الموديلات تحفظ وضع المعالجة المستخدم معها داخل ملف checkpoint / joblib، ويُعاد استخدام الوضع نفسه عند استقبال صورة من رفع الملفات أو الكاميرا.

الأوضاع التجريبية:
- `baseline`: Grayscale ثم Resize 48x48 ثم normalization. هذا هو خط الأساس الأقرب لطريقة التدريب الأصلية.
- `clahe`: baseline مع CLAHE لتحسين التباين المحلي.
- `gaussian_clahe`: Gaussian 3x3 ثم CLAHE.

صور FER-2013 مقصوصة مسبقًا حول الوجه؛ لذلك لا نشغل Face Detection عليها. أما الصور الخارجية والكاميرا فنكتشف أكبر وجه ونقصه أولًا، ثم نطبق نفس التحويلات النهائية. إذا لم يُكتشف وجه، يعالج النظام الصورة كاملة ويجب استخدام صورة وجه قريبة وواضحة.

### أوامر المرحلة الأولى

1. إنشاء مقارنة بصرية للمعالجات:

```powershell
python -m src.visualize_preprocessing --class-name happy
```

2. تدريب CNN على baseline ثم حفظ نسخة مستقلة:

```powershell
python -m src.train_cnn --epochs 45 --batch-size 128 --preprocess baseline
```

3. تدريب CNN على CLAHE:

```powershell
python -m src.train_cnn --epochs 45 --batch-size 128 --preprocess clahe
```

4. تدريب CNN على Gaussian + CLAHE:

```powershell
python -m src.train_cnn --epochs 45 --batch-size 128 --preprocess gaussian_clahe
```

5. تدريب HOG + SVM/KNN على وضع المعالجة نفسه (يستخدم Validation فقط لاختيار الإعدادات):

```powershell
python -m src.train_classical --preprocess baseline --limit 9000
python -m src.train_classical --preprocess clahe --limit 9000
python -m src.train_classical --preprocess gaussian_clahe --limit 9000
```

**مهم:** أثناء مقارنة أوضاع المعالجة لا نستخدم مجلد `test` ولا نشغل `--final-test`. نختار الوضع الأفضل من Validation فقط. بعد تثبيت الإعداد النهائي، نشغل اختبارًا نهائيًا واحدًا على Test:

```powershell
python -m src.train_cnn --epochs 45 --batch-size 128 --preprocess <BEST_MODE> --final-test
python -m src.evaluate
```

استبدل `<BEST_MODE>` بـ `baseline` أو `clahe` أو `gaussian_clahe`. ملف `models/emotion_cnn.pth` هو الموديل النشط للتطبيق، والملفات ذات أسماء الأوضاع تحفظ نسخ المقارنة.

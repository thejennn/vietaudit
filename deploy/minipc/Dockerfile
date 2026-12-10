FROM python:3.11-slim

# Tesseract (dùng vie.traineddata của dự án), libgomp cho lightgbm, phông có đủ dấu tiếng Việt.
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr libgomp1 fonts-liberation fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# render.py tìm phông theo tên file của Windows; trỏ sang phông có sẵn trên Linux.
# Không dùng Carlito cho calibri: Tesseract đọc số 0 của Carlito thành chữ O trong mã đơn hàng.
RUN mkdir -p /opt/fonts && cd /opt/fonts \
 && L=/usr/share/fonts/truetype/liberation D=/usr/share/fonts/truetype/dejavu \
 && ln -s $L/LiberationSans-Regular.ttf arial.ttf   && ln -s $L/LiberationSans-Bold.ttf arialbd.ttf \
 && ln -s $L/LiberationSerif-Regular.ttf times.ttf  && ln -s $L/LiberationSerif-Bold.ttf timesbd.ttf \
 && ln -s $D/DejaVuSans.ttf tahoma.ttf              && ln -s $D/DejaVuSans-Bold.ttf tahomabd.ttf \
 && ln -s $D/DejaVuSans.ttf calibri.ttf             && ln -s $D/DejaVuSans-Bold.ttf calibrib.ttf \
 && ln -s $D/DejaVuSans.ttf segoeui.ttf             && ln -s $D/DejaVuSans-Bold.ttf segoeuib.ttf

COPY tessdata/vie.traineddata /opt/tessdata/vie.traineddata
RUN cp /usr/share/tesseract-ocr/*/tessdata/eng.traineddata /usr/share/tesseract-ocr/*/tessdata/osd.traineddata /opt/tessdata/

ENV TESSDATA_PREFIX=/opt/tessdata \
    DOCAI_FONT_DIR=/opt/fonts \
    REVENUE_AUDIT_DATA=/app/data \
    PYTHONUNBUFFERED=1

COPY . .

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')"
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]

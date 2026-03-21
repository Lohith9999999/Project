FROM python:3.9

WORKDIR /app

# ✅ Copy requirements FIRST
COPY requirements.txt .

# ✅ Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# ✅ Then copy rest of code
COPY . .

CMD ["python", "app/app.py"]
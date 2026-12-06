FROM python:3.12-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir numpy sympy gmpy2 python-docx openpyxl reportlab pycosat
EXPOSE 8092
CMD ["python", "-m", "qwen_learning", "--state", "/data", "--base-url", "http://127.0.0.1:8091", "serve", "--host", "0.0.0.0", "--port", "8092"]

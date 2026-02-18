# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container at /app
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
# Note: For production, you might want to split this to leverage cache
# and install torch/torch-geometric separately if needed for GPU support
RUN pip install --no-cache-dir -r requirements.txt

# Copy the current directory contents into the container at /app
COPY . .

# Expose port 8000 for FastAPI
EXPOSE 8000

# Define environment variable
ENV PYTHONPATH "${PYTHONPATH}:/app/src"

# Run app.py when the container launches
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

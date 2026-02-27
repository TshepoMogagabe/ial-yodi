# Build an image that can do training and inference in SageMaker
# This is a Python 3 image that uses the nginx, gunicorn, flask stack
# for serving inferences in a stable way.
FROM artifacts.bcp.absa.co.za/docker.io/ubuntu:18.04
 
MAINTAINER Amazon AI <sage-learner@amazon.com>
 
# Set proxy environment variables
ENV HTTPS_PROXY="http://ZproxyCloud.intra.absaafrica:443"
ENV HTTP_PROXY="http://ZproxyCloud.intra.absaafrica:443"
ENV https_proxy="http://ZproxyCloud.intra.absaafrica:443"
ENV http_proxy="http://ZproxyCloud.intra.absaafrica:443"
 
# Configure pip to work with proxy and handle SSL issues
ENV PIP_TRUSTED_HOST="pypi.org pypi.python.org files.pythonhosted.org"
ENV PIP_PROXY="http://ZproxyCloud.intra.absaafrica:443"

# Set non-interactive mode to prevent prompts
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC
 
# Install system dependencies
RUN DEBIAN_FRONTEND=noninteractive apt-get -y update && apt-get install -y --no-install-recommends \
         wget \
         python3-pip \
         python3-setuptools \
         python3-dev \
         nginx \
         ca-certificates \
         build-essential \
         gcc \
         g++ \
         curl \
         libssl-dev \
         zlib1g-dev \
         libncurses5-dev \
         libncursesw5-dev \
         libreadline-dev \
         libsqlite3-dev \
         libgdbm-dev \
         libdb5.3-dev \
         libbz2-dev \
         libexpat1-dev \
         liblzma-dev \
         tk-dev \
         cmake \
         libffi-dev \
         libc6-dev \
         libopenblas-dev \
         liblapack-dev \
         gfortran \
    && rm -rf /var/lib/apt/lists/*
 
# Install Python 3.12.9 from source (matching training environment)
RUN wget --no-check-certificate https://www.python.org/ftp/python/3.12.9/Python-3.12.9.tgz && \
    tar xvf Python-3.12.9.tgz && \
    cd Python-3.12.9 && \
    ./configure --enable-optimizations && \
    make -j$(nproc) && \
    make altinstall && \
    ln -sf /usr/local/bin/python3.12 /usr/bin/python && \
    ln -sf /usr/local/bin/pip3.12 /usr/bin/pip && \
    cd .. && rm -rf Python-3.12.9*

# Upgrade pip and install setuptools
RUN python -m pip install --upgrade --no-cache-dir --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org --proxy http://ZproxyCloud.intra.absaafrica:443 pip setuptools wheel
 
# Install packages one by one to catch any failures
RUN echo "=== Installing Python packages ===" && \
    pip install --no-cache-dir --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org --proxy http://ZproxyCloud.intra.absaafrica:443 \
        numpy==1.26.4 && \
    echo "✅ numpy installed" && \
    pip install --no-cache-dir --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org --proxy http://ZproxyCloud.intra.absaafrica:443 \
        scipy==1.11.4 && \
    echo "✅ scipy installed" && \
    pip install --no-cache-dir --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org --proxy http://ZproxyCloud.intra.absaafrica:443 \
        "scikit-learn>=1.3.0,<1.6.0" && \
    echo "✅ scikit-learn installed" && \
    pip install --no-cache-dir --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org --proxy http://ZproxyCloud.intra.absaafrica:443 \
        pandas==2.3.3 && \
    echo "✅ pandas installed" && \
    pip install --no-cache-dir --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org --proxy http://ZproxyCloud.intra.absaafrica:443 \
        flask && \
    echo "✅ flask installed" && \
    pip install --no-cache-dir --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org --proxy http://ZproxyCloud.intra.absaafrica:443 \
        gunicorn && \
    echo "✅ gunicorn installed" && \
    pip install --no-cache-dir --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org --proxy http://ZproxyCloud.intra.absaafrica:443 \
        xgboost==2.1.4 && \
    echo "✅ xgboost installed" && \
    pip install --no-cache-dir --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org --proxy http://ZproxyCloud.intra.absaafrica:443 \
        joblib==1.5.2 && \
    echo "✅ joblib installed"

RUN echo "=== Python Version ===" && \
    python --version || echo "FAILED: python --version" && \
    echo "=== Pip Version ===" && \
    pip --version || echo "FAILED: pip --version" && \
    echo "=== Testing Package Imports ===" && \
    python -c "import numpy; print(f'✅ numpy version: {numpy.__version__}')" || echo "❌ FAILED: numpy import" && \
    python -c "import scipy; print(f'✅ scipy version: {scipy.__version__}')" || echo "❌ FAILED: scipy import" && \
    python -c "import sklearn; print(f'✅ sklearn version: {sklearn.__version__}')" || echo "❌ FAILED: sklearn import" && \
    python -c "import pandas; print(f'✅ pandas version: {pandas.__version__}')" || echo "❌ FAILED: pandas import" && \
    python -c "import xgboost; print(f'✅ xgboost version: {xgboost.__version__}')" || echo "❌ FAILED: xgboost import" && \
    python -c "import joblib; print(f'✅ joblib version: {joblib.__version__}')" || echo "❌ FAILED: joblib import" && \
    echo "=== Installed Packages ===" && \
    pip list
 
# Set environment variables
ENV PYTHONUNBUFFERED=TRUE
ENV PYTHONDONTWRITEBYTECODE=TRUE
ENV PATH="/opt/program:${PATH}"
 
# Copy application code
COPY decision_trees /opt/program
COPY custom_class.py /usr/local/bin
COPY gunicorn /opt/program/start_server.py

WORKDIR /opt/program
FROM artifacts.bcp.absa.co.za/docker.io/ubuntu:18.04
 
MAINTAINER Amazon AI <sage-learner@amazon.com>
 
# Set proxy environment variables

ENV HTTPS_PROXY="http://ZproxyCloud.intra.absaafrica:443"

ENV HTTP_PROXY="http://ZproxyCloud.intra.absaafrica:443"

ENV https_proxy="http://ZproxyCloud.intra.absaafrica:443"

ENV http_proxy="http://ZproxyCloud.intra.absaafrica:443"
 
# Configure pip to work with proxy and handle SSL issues

ENV PIP_TRUSTED_HOST="pypi.org pypi.python.org files.pythonhosted.org"

ENV PIP_PROXY="http://ZproxyCloud.intra.absaafrica:443"
 
# Set non-interactive mode to prevent prompts

ENV DEBIAN_FRONTEND=noninteractive

ENV TZ=UTC
 
# Install system dependencies

RUN apt-get -y update && apt-get install -y --no-install-recommends \

    wget \

    python3-pip \

    python3-setuptools \

    python3-dev \

    nginx \

    ca-certificates \

    build-essential \

    gcc \

    g++ \

    curl \

    libssl-dev \

    zlib1g-dev \

    libncurses5-dev \

    libncursesw5-dev \

    libreadline-dev \

    libsqlite3-dev \

    libgdbm-dev \

    libdb5.3-dev \

    libbz2-dev \

    libexpat1-dev \

    liblzma-dev \

    tk-dev \

    cmake \

    libffi-dev \

    libc6-dev \
&& rm -rf /var/lib/apt/lists/*
 
# Install Python 3.12.9 from source

RUN wget --no-check-certificate https://www.python.org/ftp/python/3.12.9/Python-3.12.9.tgz && \

    tar xvf Python-3.12.9.tgz && \

    cd Python-3.12.9 && \

    ./configure --enable-optimizations && \

    make -j$(nproc) && \

    make altinstall && \

    ln -sf /usr/local/bin/python3.12 /usr/bin/python && \

    ln -sf /usr/local/bin/pip3.12 /usr/bin/pip && \

    cd .. && rm -rf Python-3.12.9*
 
# Set PATH to prioritize Python 3.12.9

ENV PATH="/usr/local/bin:$PATH"
 
# Upgrade pip and install setuptools

RUN python -m pip install --upgrade --no-cache-dir pip setuptools wheel
 
# Install Python packages using Python 3.12.9

RUN python -m pip install --no-cache-dir \

    numpy==1.26.4 \

    scipy==1.11.4 \

    "scikit-learn>=1.3.0,<1.6.0" \

    pandas==2.2.3 \

    flask \

    gunicorn \

    xgboost==2.1.4 \

    joblib==1.5.2
 
# Verify Python installation and packages

RUN python --version && \

    pip --version && \

    python -c "import numpy; print(f'numpy version: {numpy.__version__}')" && \

    python -c "import scipy; print(f'scipy version: {scipy.__version__}')" && \

    python -c "import sklearn; print(f'sklearn version: {sklearn.__version__}')" && \

    python -c "import pandas; print(f'pandas version: {pandas.__version__}')" && \

    pip list
 
# Set environment variables

ENV PYTHONUNBUFFERED=TRUE

ENV PYTHONDONTWRITEBYTECODE=TRUE

ENV PATH="/opt/program:${PATH}"
 
# Set up the program in the image
COPY decision_trees /opt/program
COPY custom_class.py /usr/local/bin
COPY gunicorn /usr/local/bin
 
WORKDIR /opt/program
 
# Start the inference server using Python 3.12.9

CMD ["/usr/local/bin/python3.12", "-m", "gunicorn", "-w", "4", "-b", "0.0.0.0:8080", "start_server:app"]
 
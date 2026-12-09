# Build with a verified digest of the python base image; at run time only the immutable ID of the built image is accepted.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
RUN python -m pip install --no-cache-dir \
    pytest==8.3.4 iniconfig==2.0.0 packaging==24.2 pluggy==1.5.0
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
USER 65534:65534
WORKDIR /tmp

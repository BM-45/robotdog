# ROS IMAGE
FROM rwthika/ros:noetic-desktop-full

# Set up the workspace
WORKDIR /workspace/src

# Install common utilities
RUN apt update -y && \
    apt install -y --no-install-recommends \
    software-properties-common \
    tree \
    vim \
    less \
    htop \
    wget \
    curl \
    zsh \
    git && \
    rm -rf /var/lib/apt/lists/*

# Install Gazebo Classic
RUN apt-get update && apt-get install -y lsb-release && \
    sh -c 'echo "deb http://packages.osrfoundation.org/gazebo/ubuntu-stable `lsb_release -cs` main" > /etc/apt/sources.list.d/gazebo-stable.list' && \
    wget https://packages.osrfoundation.org/gazebo.key -O - | apt-key add - && \
    apt-get update && \
    apt-get install -y \
    libgazebo11-dev && \
    rm -rf /var/lib/apt/lists/*

# Installing ros controllers.
RUN apt-get update && apt-get install -y \
    ros-noetic-ros-control \
    ros-noetic-ros-controllers

COPY requirements.txt /workspace/requirements.txt
RUN pip3 install --no-cache-dir -r /workspace/requirements.txt
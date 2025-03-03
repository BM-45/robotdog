# Installing ROS Humble as the base Image.
FROM osrf/ros:humble-desktop-full


# Set up the workspace
WORKDIR /workspace
RUN mkdir -p src

# Install common utilities
RUN apt update -y && apt install -y \
    software-properties-common \
    tree \
    vim \
    less \
    htop \
    wget \
    curl \
    zsh \
    git

# Installing Gazebo fortress.
RUN apt-get update \
    && apt-get install -y lsb-release gnupg \
    && curl https://packages.osrfoundation.org/gazebo.gpg -o \
    /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] \
    http://packages.osrfoundation.org/gazebo/ubuntu-stable $(lsb_release -cs) main"  | \
    tee /etc/apt/sources.list.d/gazebo-stable.list > /dev/null \
    && apt-get update \
    && apt-get install -y ignition-fortress




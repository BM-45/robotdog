import platform
import os
from pathlib import Path

def detect_os_and_set_env():
    """
    Detect the operating system and set environment variables for Docker.
    """
    os_name = platform.system()
    if os_name == 'Windows':
        os.environ['DOCKER_DISPLAY'] = 'host.docker.internal:0'
        os.environ['DOCKER_X11_PATH'] = 'C:/tmp/.X11-unix'
    elif os_name == 'Linux':
        os.environ['DOCKER_DISPLAY'] = os.environ.get('DISPLAY', ':0')
        os.environ['DOCKER_X11_PATH'] = '/tmp/.X11-unix'
    elif os_name == 'Darwin':  # macOS
        os.environ['DOCKER_DISPLAY'] = os.environ.get('DISPLAY', ':0')
        os.environ['DOCKER_X11_PATH'] = '/private/tmp/.X11-unix'
    else:
        raise Exception(f"Unsupported OS: {os_name}")

    return os_name, os.environ['DOCKER_DISPLAY'], os.environ['DOCKER_X11_PATH']

def create_docker_instance_with_env(name, args):
    """
    Create a Docker instance using environment variables set based on the OS.
    """
    options = ""
    
    # Arguments for docker run command.
    if args.get('rm'):
        options += " --rm "
    if args.get('it'):
        options += " -it "
    
    # Display forwarding request for GUI applications.
    if args.get('display'):
        if platform.system() in ['Linux', 'Darwin']:
            xhost_status = os.system("xhost +local:root")
            if xhost_status != 0:
                print("Warning: 'xhost' command failed. Ensure it is installed and configured.")
        
        volume_bind = f'"{Path(os.getcwd()).as_posix()}:/workspace"'
        options += f"--privileged -e DISPLAY={os.environ['DOCKER_DISPLAY']} --net=host -v {os.environ['DOCKER_X11_PATH']}:/tmp/.X11-unix/ -v {volume_bind} "

    print(f"Creating {name} instance")

    # Determine workspace volume (default to HOME/workspace)
    project_volume = args.get('workspace', f"/workspace")

    # Construct Docker run command
    cmd = f"docker run --name {name}  {options} robotsimulation "
    # -v {project_volume}:/root/PuppyPi/ "
    
    print(cmd)
    
    # Execute the command unless it's a dry run
    if not args.get('dry_run'):
        os.system(cmd)

def main():
    """
    Main function to detect OS, set environment variables, and create a Docker instance.
    """
    # Detect OS and set environment variables
    os_name, docker_display, docker_x11_path = detect_os_and_set_env()
    
    print(f"Detected OS: {os_name}")
    print(f"Set DISPLAY: {docker_display}")
    print(f"Set X11 Path: {docker_x11_path}")

    # Example arguments for creating a Docker instance
    args = {
        'rm': True,
        'it': True,
        'display': True,
        'workspace': 'C:/Users/bhanu \ mallik',
        'dry_run': False  # Set to True for testing without running the command
    }

    # Create or attach to a Docker instance
    create_docker_instance_with_env('Robot_Simulation', args)

if __name__ == '__main__':
    main()

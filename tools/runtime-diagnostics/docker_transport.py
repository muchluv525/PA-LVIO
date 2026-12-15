"""Translate local replay Docker commands to an optional WSL engine."""
from pathlib import PureWindowsPath


def wsl_path(path):
    p=PureWindowsPath(path)
    if not p.drive:
        return str(path)
    return f"/mnt/{p.drive[0].lower()}/" + "/".join(p.parts[1:])


def for_wsl(command, distro, cwd=None):
    if not distro or command[0]!="docker":
        return command,cwd
    wsl=["wsl","-d",distro,"-u","root"]
    if cwd is not None:
        wsl+=["--cd",wsl_path(cwd)]
    docker=[]
    i=0
    while i<len(command):
        arg=command[i]
        if arg=="--mount" and command[i+1].startswith("type=bind,source="):
            source,rest=command[i+1][len("type=bind,source="):].split(",",1)
            docker+=["--mount",f"type=bind,source={wsl_path(source)},{rest}"]
            i+=2
        elif arg=="--gpus" and command[i+1]=="all":
            docker+=["--device","/dev/dxg",
                     "--mount","type=bind,source=/usr/lib/wsl/lib,target=/usr/lib/wsl/lib,readonly",
                     "--mount","type=bind,source=/usr/lib/wsl/drivers,target=/usr/lib/wsl/drivers,readonly",
                     "--env","LD_LIBRARY_PATH=/usr/lib/wsl/lib:/opt/pa-lvio/tbb:/usr/local/cuda/lib64"]
            i+=2
        else:
            docker.append(arg)
            i+=1
    return wsl+["--",*docker],None

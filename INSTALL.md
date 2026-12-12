# Reproduce this version · 固定版本安装

Use a fresh Python 3.9+ virtual environment with Git available. Pick one command pair below. Each wheel carries its own synthetic fixtures. The first command installs only the selected tool from [this code commit](https://github.com/ls-787/rollout-lab/tree/cd0dbe60b385c909c74c33c17b39ce5126796a90).

使用安装了 Git 的 Python 3.9 以上虚拟环境。从下方选择需要的一项即可。每个安装包都自带示例。复现实验所需的额外依赖见各项目单独的说明。

### [grposcope](grposcope/)

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git@cd0dbe60b385c909c74c33c17b39ce5126796a90#subdirectory=grposcope'
grposcope --demo
```

### [ratioglass](ratioglass/)

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git@cd0dbe60b385c909c74c33c17b39ce5126796a90#subdirectory=ratioglass'
ratioglass --demo
```

### [endtrace](endtrace/)

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git@cd0dbe60b385c909c74c33c17b39ce5126796a90#subdirectory=endtrace'
endtrace --demo
```

### [rewardmixer](rewardmixer/)

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git@cd0dbe60b385c909c74c33c17b39ce5126796a90#subdirectory=rewardmixer'
rewardmixer --demo
```

### [policyclock](policyclock/)

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git@cd0dbe60b385c909c74c33c17b39ce5126796a90#subdirectory=policyclock'
policyclock --demo
```

### [klpilot](klpilot/)

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git@cd0dbe60b385c909c74c33c17b39ce5126796a90#subdirectory=klpilot'
klpilot --demo
```

### [rewardprobe](rewardprobe/)

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git@cd0dbe60b385c909c74c33c17b39ce5126796a90#subdirectory=rewardprobe'
rewardprobe --demo
```

### [groupquota](groupquota/)

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git@cd0dbe60b385c909c74c33c17b39ce5126796a90#subdirectory=groupquota'
groupquota --demo
```

### [rolloutstitch](rolloutstitch/)

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git@cd0dbe60b385c909c74c33c17b39ce5126796a90#subdirectory=rolloutstitch'
rolloutstitch --demo
```

### [returnpath](returnpath/)

```sh
python -m pip install 'git+https://github.com/ls-787/rollout-lab.git@cd0dbe60b385c909c74c33c17b39ce5126796a90#subdirectory=returnpath'
returnpath --demo
```

## Reproduce the complete local walkthrough

```sh
git clone https://github.com/ls-787/rollout-lab.git
cd rollout-lab
git checkout --detach cd0dbe60b385c909c74c33c17b39ce5126796a90
python walkthrough.py
python verify.py
```

Only the last two commands are offline. [Compatibility notes](CHANGELOG.md) · [Home](README.md)

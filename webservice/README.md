[TOC]

# 3DGS training & mesh extraction web service

### install nvm & node js
```
wget -qO- https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.7/install.sh | bash

nvm install v20.10.0

```


### install dependencies
```
sudo apt install colmap

sudo apt install imagemagick

sudo apt install libtbb2-dev
```


### compile mvs-texturing
```
git clone https://github.com/nmoehrle/mvs-texturing.git

cd mvs-texturing

mkdir build && cd build && cmake ..

make -j8

```


### install & run webserivce
```
cd webservice

npm run build-all

bash ./start_service.sh
```


#### gs webserivce Server is running on port 3000
```
    http://localhost:3000
```




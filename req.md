## The libs needed for emded uas
```
mujoco
numpy
scipy
opencv-python
ultralytics
matplotlib
plotly
gradio
```
## pip commands for installation
### virtual env"
```
python -m venv venv
.\venv\Scripts\activate
```
## pip upgrade for pytorch
```
python -m pip install --upgrade pip
```
## 3. pytorch with cuda if you have nvida gpu
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```
## 4. mujoco
```
pip install mujoco
```
## 5. math and physics
```
pip install numpy
pip install scipy
```
## 6. cv 
```
pip install opencv-python
pip install ultralytics
```
## 7. plots
```
pip install matplotlib
pip install plotly
```
## 8. gradio
```
pip install gradio
```
## 9. pytorch
```
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
```
## 10. gymnasium
```
pip install onnx onnxslim onnxruntime gymnasium stable-baselines3
```
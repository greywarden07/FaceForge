# 🎭 FaceForge

**AI-Powered Face Swapping and Enhancement Tool**

FaceForge is a sophisticated, feature-rich application for real-time face swapping and enhancement using state-of-the-art AI models. Built with Python and powered by deep learning technologies, it offers both command-line and graphical user interfaces for seamless face manipulation in images and videos.

![FaceForge Banner](https://img.shields.io/badge/FaceForge-AI%20Face%20Swapping-blue?style=for-the-badge&logo=python)

## ✨ Features

### 🎯 Core Capabilities
- **High-Quality Face Swapping**: Advanced AI-powered face swapping with natural results
- **Face Enhancement**: GFPGAN-based face enhancement for improved image quality
- **Multi-Face Processing**: Support for multiple faces in single image/video
- **Real-Time Processing**: Live camera feed processing with real-time face swapping
- **Cross-Platform**: Windows, Linux, and macOS support

### 🖼️ Media Support
- **Image Formats**: PNG, JPG, JPEG, GIF, BMP
- **Video Formats**: MP4, MKV
- **Output Options**: Configurable video encoding (H.264, H.265, VP9)
- **Audio Preservation**: Maintain original audio tracks in video processing

### 🧠 Advanced AI Features
- **Intelligent Face Mapping**: Automatic face clustering and mapping
- **NSFW Content Filter**: Built-in content safety detection
- **Color Correction**: Advanced color matching between source and target
- **Mouth Mask Technology**: Preserve natural mouth movements
- **Face Quality Enhancement**: GFPGAN integration for superior results

### 🎛️ User Interface
- **Modern GUI**: CustomTkinter-based intuitive interface
- **Real-Time Preview**: Live preview of processing results
- **Drag & Drop**: Easy file selection with drag-and-drop support
- **Progress Tracking**: Real-time processing progress indicators
- **Settings Persistence**: Automatic saving of user preferences

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- CUDA-compatible GPU (recommended) or DirectML support
- 8GB+ RAM (16GB recommended for video processing)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/FaceForge.git
   cd FaceForge
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download required models:**
   Models will be automatically downloaded on first run, or manually place them in the `models/` directory:
   - `GFPGANv1.4.pth` (Face enhancement model)
   - `inswapper_128_fp16.onnx` (Face swapping model)

### Quick Launch

**With CUDA (NVIDIA GPU):**
```bash
# Windows
run-cuda.bat

# Linux/macOS
python run.py --execution-provider cuda
```

**With DirectML (AMD/Intel GPU):**
```bash
# Windows
run-directml.bat

# Linux/macOS
python run.py --execution-provider dml
```

**CPU Only:**
```bash
python run.py --execution-provider cpu
```

## 🎮 Usage Guide

### Graphical Interface

1. **Launch the application:**
   ```bash
   python run.py
   ```

2. **Select source and target:**
   - Click "Select Source Face" to choose the face you want to use
   - Click "Select Target" to choose the image/video to modify
   - Use the swap button (↔) to quickly swap source and target

3. **Configure options:**
   - **Many Faces**: Process all faces in the target
   - **Face Enhancer**: Enable GFPGAN enhancement
   - **Keep FPS**: Maintain original video frame rate
   - **Keep Audio**: Preserve original audio track
   - **Map Faces**: Advanced face mapping mode
   - **NSFW Filter**: Enable content safety filtering

4. **Process and save:**
   - Click "Start" to begin processing
   - Choose output location when prompted
   - Monitor progress in real-time

### Command Line Interface

**Basic face swap:**
```bash
python run.py -s source.jpg -t target.mp4 -o output.mp4
```

**Advanced processing:**
```bash
python run.py \
  --source source.jpg \
  --target target.mp4 \
  --output output.mp4 \
  --frame-processor face_swapper face_enhancer \
  --many-faces \
  --keep-audio \
  --video-quality 18 \
  --execution-provider cuda
```

### Live Camera Mode

Enable real-time face swapping with your webcam:

```bash
python run.py --execution-provider cuda --live-mirror --live-resizable
```

## ⚙️ Configuration Options

### Command Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `-s, --source` | Source face image path | - |
| `-t, --target` | Target image/video path | - |
| `-o, --output` | Output file path | - |
| `--frame-processor` | Processing pipeline | `face_swapper` |
| `--many-faces` | Process all faces | `False` |
| `--map-faces` | Enable face mapping | `False` |
| `--nsfw-filter` | Enable NSFW filtering | `False` |
| `--keep-fps` | Maintain original FPS | `False` |
| `--keep-audio` | Preserve audio | `True` |
| `--keep-frames` | Keep temporary frames | `False` |
| `--video-encoder` | Video encoder | `libx264` |
| `--video-quality` | Video quality (0-51) | `18` |
| `--execution-provider` | AI backend | `cpu` |
| `--max-memory` | Max RAM usage (GB) | Auto |

### Execution Providers

- **CUDA**: NVIDIA GPU acceleration (recommended)
- **DirectML**: AMD/Intel GPU acceleration
- **CPU**: CPU-only processing (slowest)
- **ROCm**: AMD GPU on Linux

### Video Encoders

- **libx264**: H.264 (broad compatibility)
- **libx265**: H.265 (better compression)
- **libvpx-vp9**: VP9 (web-optimized)

## 🏗️ Architecture

### Core Modules

```
FaceForge/
├── modules/
│   ├── core.py              # Main application logic
│   ├── ui.py                # GUI interface
│   ├── globals.py           # Global configuration
│   ├── face_analyser.py     # Face detection & clustering
│   ├── predicter.py         # NSFW content detection
│   ├── video_capture.py     # Camera handling
│   ├── cluster_analysis.py  # Face clustering algorithms
│   ├── utilities.py         # Utility functions
│   └── processors/
│       └── frame/
│           ├── face_swapper.py    # Face swapping logic
│           ├── face_enhancer.py   # Face enhancement
│           └── core.py            # Frame processing core
├── models/                  # AI model files
├── run.py                  # Main entry point
└── requirements.txt        # Dependencies
```

### Key Technologies

- **InsightFace**: Face detection and recognition
- **ONNX Runtime**: Optimized AI model inference
- **OpenCV**: Computer vision operations
- **GFPGAN**: Generative face enhancement
- **PyTorch**: Deep learning framework
- **CustomTkinter**: Modern GUI framework

## 🔧 Advanced Features

### Face Mapping System

FaceForge includes an intelligent face mapping system that:
- Automatically clusters similar faces in videos
- Maps source faces to specific target faces
- Maintains consistency across video frames
- Supports multiple face swaps simultaneously

### Real-Time Processing

The application supports real-time face swapping with:
- Live camera input
- Adjustable processing quality
- Mirror mode for natural viewing
- Resizable preview windows

### Performance Optimization

- **Multi-threading**: Parallel processing for better performance
- **Memory Management**: Efficient memory usage for large videos
- **GPU Acceleration**: CUDA and DirectML support
- **Batch Processing**: Optimized frame processing
- **Caching**: Smart caching for repeated operations

## 📊 Performance Guidelines

### System Requirements

**Minimum:**
- CPU: Intel i5 / AMD Ryzen 5
- RAM: 8GB
- GPU: GTX 1060 / RX 580 (optional)
- Storage: 2GB free space

**Recommended:**
- CPU: Intel i7 / AMD Ryzen 7
- RAM: 16GB+
- GPU: RTX 3060 / RX 6600 XT or better
- Storage: SSD with 5GB+ free space

### Processing Times (Approximate)

| Resolution | GPU (RTX 3070) | CPU (i7-10700K) |
|------------|----------------|-----------------|
| 720p (30s) | 2-3 minutes | 15-20 minutes |
| 1080p (30s) | 4-5 minutes | 30-40 minutes |
| 4K (30s) | 10-15 minutes | 2-3 hours |

## 🛠️ Development

### Setting Up Development Environment

1. **Clone and setup:**
   ```bash
   git clone https://github.com/your-username/FaceForge.git
   cd FaceForge
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Install development dependencies:**
   ```bash
   pip install black flake8 pytest
   ```

3. **Run tests:**
   ```bash
   pytest tests/
   ```

### Code Structure

- **Modular Design**: Clean separation of concerns
- **Type Hints**: Comprehensive type annotations
- **Error Handling**: Robust error handling throughout
- **Logging**: Detailed logging for debugging
- **Documentation**: Comprehensive docstrings

### Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 🔒 Safety & Ethics

### Content Safety
- Built-in NSFW content detection
- Ethical use guidelines included
- Content filtering capabilities
- User consent recommendations

### Privacy
- Local processing (no cloud dependency)
- No data collection or telemetry
- User data remains on device
- Secure temporary file handling

## 🐛 Troubleshooting

### Common Issues

**Model Download Errors:**
```bash
# Manually download models to models/ directory
# Check internet connection and firewall settings
```

**CUDA Out of Memory:**
```bash
# Reduce video resolution or use --max-memory flag
python run.py --max-memory 8
```

**Face Detection Issues:**
- Ensure good lighting in source/target images
- Use high-quality, front-facing photos
- Check that faces are clearly visible and unobstructed

**Performance Issues:**
- Enable GPU acceleration with `--execution-provider cuda`
- Close other applications to free up RAM
- Use lower video quality settings for faster processing

### Log Files

Enable detailed logging for debugging:
```bash
python run.py --log-level debug
```

Logs are saved to `logs/faceforge.log`

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **InsightFace** - Face analysis toolkit
- **GFPGAN** - Face enhancement technology
- **OpenNSFW2** - Content safety detection
- **CustomTkinter** - Modern GUI framework
- **ONNX Runtime** - Optimized inference engine

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/your-username/FaceForge/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-username/FaceForge/discussions)
- **Documentation**: [Wiki](https://github.com/your-username/FaceForge/wiki)

## 🗺️ Roadmap

- [ ] Video batch processing
- [ ] Additional AI models integration
- [ ] Mobile app version
- [ ] Cloud processing option
- [ ] Advanced video editing features
- [ ] Plugin system for extensibility

---

**⚠️ Disclaimer**: This tool is for educational and creative purposes. Users are responsible for ensuring ethical use and compliance with local laws. Always obtain proper consent before processing images or videos of other people.

---

<div align="center">

**Made with ❤️ by the FaceForge Team**

[⭐ Star this repo](https://github.com/your-username/FaceForge) | [🐛 Report Bug](https://github.com/your-username/FaceForge/issues) | [💡 Request Feature](https://github.com/your-username/FaceForge/issues)

</div>
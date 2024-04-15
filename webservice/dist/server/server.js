"use strict";
var __importDefault = (this && this.__importDefault) || function (mod) {
    return (mod && mod.__esModule) ? mod : { "default": mod };
};
Object.defineProperty(exports, "__esModule", { value: true });
const express_1 = __importDefault(require("express"));
const multer_1 = __importDefault(require("multer"));
const path_1 = __importDefault(require("path"));
const fs_1 = __importDefault(require("fs"));
const http_1 = __importDefault(require("http"));
const util_1 = require("util");
const readdir = (0, util_1.promisify)(fs_1.default.readdir);
const port = 3000;
class App {
    constructor(port) {
        this.port = port;
        this.app = (0, express_1.default)();
        // Serve static files from the dist directory
        this.app.use(express_1.default.static(path_1.default.join(__dirname, '..')));
        this.app.use(express_1.default.static(path_1.default.join(__dirname, '../client')));
        this.app.use(express_1.default.static(path_1.default.join(__dirname, '../obj')));
        const sceneStorage = multer_1.default.diskStorage({
            destination: function (req, file, cb) {
                // Construct the absolute path to the scenes directory
                const destinationPath = path_1.default.join(__dirname, '../../scenes/');
                // Pass the destination path to the callback
                cb(null, destinationPath);
            },
            filename: function (req, file, cb) {
                cb(null, file.originalname);
            }
        });
        // Storage configuration for .obj files
        const objStorage = multer_1.default.diskStorage({
            destination: '../obj/', // Specify the destination folder for .obj files
            filename: function (req, file, cb) {
                cb(null, file.originalname);
            }
        });
        const uploadScene = (0, multer_1.default)({ storage: sceneStorage });
        const uploadObj = (0, multer_1.default)({ storage: objStorage }); // Create multer instance for .obj files
        // Serve static files from the "public" directory
        this.app.use(express_1.default.static(path_1.default.join(__dirname, 'public')));
        // Serve uploaded files from the "scenes" directory directly
        this.app.use('/scenes', express_1.default.static(path_1.default.join(__dirname, '../..', 'scenes')));
        this.app.use('/scripts', express_1.default.static(path_1.default.join(__dirname, '../..', 'scripts')));
        //app.use('/node_modules', express.static(path.join(__dirname, '..', 'node_modules')));
        this.app.post('/upload_scenes', uploadScene.single('file'), (req, res) => {
            if (!req.file) {
                return res.status(400).send('No file was uploaded.');
            }
            if (req.file && req.file.filename) {
                const uploadedFilePath = `scenes/${req.file.filename}`;
                console.log("upload scenes file path:", uploadedFilePath);
                if (req.file.mimetype === 'application/zip' || req.file.mimetype === 'application/x-zip-compressed') {
                    // Extract zip file
                    const scenePath = path_1.default.join('scenes', req.file.filename.replace('.zip', ''));
                    const extractPath = path_1.default.join(scenePath, 'images');
                    // Assuming the shell script is located in the scripts folder
                    const scriptPath = path_1.default.join(__dirname, '../../scripts', 'process_images.sh');
                    // Assuming you are using child_process to execute the shell script
                    const { spawn } = require('child_process');
                    console.log(`preprocess image script:${scriptPath}, scene:${scenePath}`);
                    const shell = spawn('bash', [scriptPath, scenePath]);
                    shell.stdout.on('data', (data) => {
                        console.log(`Preprocess image output: ${data}`);
                    });
                    shell.stderr.on('data', (data) => {
                        const message = data.toString();
                        if (message.toLowerCase().includes('error')) {
                            console.error(`Preprocess image error: ${message}`);
                        }
                        else {
                            console.log(`Preprocess image message: ${message}`);
                        }
                    });
                    shell.on('close', (code) => {
                        console.log(`Preprocess image exited with code ${code}`);
                        if (code === 0) {
                            const extractedImages = fs_1.default.readdirSync(extractPath);
                            // Send response with list of extracted images
                            res.json({ extractedImages });
                        }
                        else {
                            res.status(500).send('Error preprocess image.');
                        }
                    });
                }
                else if (['video/mp4', 'video/avi', 'video/mpeg', 'video/quicktime', 'video/x-ms-wmv', 'video/x-msvideo', 'video/x-flv', 'video/webm', 'video/ogg'].includes(req.file.mimetype)) {
                    const scenePath = path_1.default.join('scenes', req.file.filename);
                    // Assuming the shell script is located in the scripts folder
                    const scriptPath = path_1.default.join(__dirname, '../../scripts', 'process_video.sh');
                    console.log(`preprocess video script:${scriptPath}, filename:${scenePath}`);
                    // Assuming you are using child_process to execute the shell script
                    const { spawn } = require('child_process');
                    const shell = spawn('bash', [scriptPath, scenePath, req.body.maxFrames]);
                    shell.stdout.on('data', (data) => {
                        console.log(`Preprocess video output: ${data}`);
                    });
                    shell.stderr.on('data', (data) => {
                        const message = data.toString();
                        if (message.toLowerCase().includes('error')) {
                            console.error(`Preprocess video error: ${message}`);
                        }
                        else {
                            console.log(`Preprocess video message: ${message}`);
                        }
                    });
                    shell.on('close', (code) => {
                        console.log(`Preprocess video exited with code ${code}`);
                        if (code === 0) {
                            console.log('Video file processed successfully.');
                            res.json({ filePath: uploadedFilePath });
                        }
                        else {
                            res.status(500).send('Error preprocess video.');
                        }
                    });
                }
                else {
                    return res.status(400).send('The file format is not supported.');
                }
            }
            else {
                return res.status(400).send('No file was uploaded.');
            }
        });
        // New route for uploading .obj files
        this.app.post('/upload_obj', uploadObj.single('file'), (req, res) => {
            if (!req.file) {
                return res.status(400).send('No .obj file was uploaded.');
            }
            // Assuming 'uploads' is the directory where you store uploaded files
            const filePath = path_1.default.join(__dirname, '../dist/obj', req.file.filename);
            // Send the file path as JSON response
            res.json({ filePath: filePath });
        });
        // Endpoint to get list of uploaded scene files
        this.app.get('/update_scene_list', (req, res) => {
            const fs = require('fs');
            const path = require('path');
            fs.readdir('scenes/', (err, files) => {
                if (err) {
                    res.status(500).send('Unable to scan directory.');
                    return;
                }
                let sceneSets = new Set(); // Use a Set to store unique scene ID
                files.forEach(file => {
                    // Check if the item is a file
                    if (fs.statSync(path.join('scenes/', file)).isFile()) {
                        // Remove the file extension and add the scene to the Set
                        const scene = file.substring(0, file.lastIndexOf('.')) || file;
                        sceneSets.add(scene);
                    }
                });
                // Convert the Set to an Array and send it as JSON
                res.json([...sceneSets]);
            });
        });
        this.app.get('/get_media_info/:scenename', async (req, res) => {
            const scenename = req.params.scenename;
            const uploadsDir = path_1.default.join(__dirname, '../..', 'scenes');
            let mediaInfo = { video: null, images: [] };
            try {
                const filesAndDirs = await readdir(uploadsDir);
                // Check for a video file matching the scenename
                var videoExtensions = ['.mp4', '.avi', '.mkv', '.mov', '.wmv'];
                const videoFile = filesAndDirs.find(file => file.startsWith(scenename) && file.endsWith('.mp4'));
                if (videoFile) {
                    mediaInfo.video = path_1.default.join('scenes', videoFile);
                }
                // Check if there's a directory matching the scenename and list images if it exists
                if (filesAndDirs.includes(scenename)) {
                    const imagesDir = path_1.default.join(uploadsDir, scenename, 'images');
                    const imageFiles = await readdir(imagesDir);
                    mediaInfo.images = imageFiles.filter(file => /\.(jpg|jpeg|png)$/i.test(file))
                        .map(image => path_1.default.join('scenes', scenename, 'images', image));
                }
                res.json(mediaInfo);
            }
            catch (error) {
                console.error('Failed to fetch media info:', error);
                res.status(500).send('Internal Server Error');
            }
        });
        // Custom route to invoke preprocess script
        this.app.get('/run_preprocessing', (req, res) => {
            const { scene } = req.query;
            const scenePath = path_1.default.join('scenes', String(scene));
            // Assuming the shell script is located in the scripts folder
            const scriptPath = path_1.default.join(__dirname, '../../scripts', 'process_colmap.sh');
            // Assuming you are using child_process to execute the shell script
            const { spawn } = require('child_process');
            console.log(`preprocess image script:${scriptPath}, scenePath:${scenePath}, scene:${scene}`);
            const shell = spawn('bash', [scriptPath, String(scenePath)]);
            shell.stdout.on('data', (data) => {
                console.log(`Preprocess image output: ${data}`);
            });
            shell.stderr.on('data', (data) => {
                const message = data.toString();
                if (message.toLowerCase().includes('error')) {
                    console.error(`Preprocess image error: ${message}`);
                }
                else {
                    console.log(`Preprocess image message: ${message}`);
                }
            });
            shell.on('close', (code) => {
                console.log(`Preprocess image exited with code ${code}`);
                if (code === 0) {
                    res.status(200).send('Preprocess image executed successfully.');
                }
                else {
                    res.status(500).send('Error preprocess image.');
                }
            });
        });
        // Endpoint to run the shell script
        this.app.get('/run_training', (req, res) => {
            const { scene } = req.query;
            const defaultModelPath = '/home/wzong/Workspace/3dgs/3D_Reconstruction/gaussian-splatting/'; // Replace this with the actual absolute path to your model1 directory
            const modelPathArgIndex = process.argv.indexOf('--modelPath');
            const modelPath = modelPathArgIndex !== -1 ? process.argv[modelPathArgIndex + 1] : defaultModelPath;
            // Construct the full path to the train.py script
            const scenePath = path_1.default.join('scenes', String(scene));
            console.log(`run_training scene:${scene}, model path:${modelPath}`);
            const train_script = path_1.default.join(modelPath, 'train.py');
            const scriptPath = path_1.default.join(__dirname, '../../scripts', 'run_train.sh');
            // Assuming you are using child_process to execute the shell script
            const { spawn } = require('child_process');
            console.log(`train script:${train_script}`);
            // Execute the shell script with the modified modelPath
            const shell = spawn('bash', [scriptPath, train_script, scenePath]);
            shell.stdout.on('data', (data) => {
                console.log(`Run trainning output: ${data}`);
            });
            shell.stderr.on('data', (data) => {
                const message = data.toString();
                if (message.toLowerCase().includes('error')) {
                    console.error(`Run trainning error: ${message}`);
                }
                else {
                    console.log(`Run trainning successfully: ${message}`);
                }
            });
            shell.on('close', (code) => {
                console.log(`Run trainning exited with code ${code}`);
                if (code === 0) {
                    res.status(200).send('Run trainning successfully.');
                }
                else {
                    res.status(500).send('Error executing run trainning.');
                }
            });
        });
        this.server = new http_1.default.Server(this.app);
    }
    Start() {
        this.server.listen(this.port, () => {
            console.log(`Server listening on port ${this.port}.`);
        });
    }
}
new App(port).Start();

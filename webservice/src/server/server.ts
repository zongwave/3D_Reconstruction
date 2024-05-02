import express from 'express';
import multer from 'multer';
import path from 'path';
import fs from 'fs';
import http from 'http'

import { promisify } from 'util';
const readdir = promisify(fs.readdir);

const port: number = 3000

class App {
    private server: http.Server
    private port: number
    private app: express.Application;

    constructor(port: number) {
        this.port = port
        this.app = express()
        // Serve static files from the dist directory
        this.app.use(express.static(path.join(__dirname, '../../public')));
        this.app.use(express.static(path.join(__dirname, '../../output')));
        this.app.use(express.static(path.join(__dirname, '../../output/scenes')));

        this.app.use(express.static(path.join(__dirname, '..')));
        this.app.use(express.static(path.join(__dirname, '../client')));
        this.app.use(express.static(path.join(__dirname, '../obj')));
        console.log("__dirname:", __dirname);

        // Serve uploaded files from the "scenes" directory directly
        this.app.use('/scenes', express.static(path.join(__dirname, '../..', 'scenes')));
        this.app.use('/scripts', express.static(path.join(__dirname, '../..', 'scripts')));

        const sceneStorage = multer.diskStorage({
            destination: function (req, file, cb) {
                // Construct the absolute path to the scenes directory
                const destinationPath = path.join(__dirname, '../../scenes/');

                // Check if the directory exists
                if (!fs.existsSync(destinationPath)) {
                    // If the directory does not exist, create it
                    fs.mkdirSync(destinationPath, { recursive: true });
                }
                // Pass the destination path to the callback
                cb(null, destinationPath);
            },
            filename: function (req, file, cb) {
                cb(null, file.originalname);
            }
        });

        const uploadScene = multer({ storage: sceneStorage });

        this.app.post('/upload_scenes', uploadScene.single('file'), (req, res) => {
            if (!req.file) {
                return res.status(400).send('No file was uploaded.');
            }

            if (req.file && req.file.filename) {
                const uploadedFilePath = `scenes/${req.file.filename}`;
                console.log("upload scenes file path:", uploadedFilePath);
                if (req.file.mimetype === 'application/zip' || req.file.mimetype === 'application/x-zip-compressed') {
                    // Extract zip file
                    const scenePath = path.join('scenes', req.file.filename.replace('.zip', ''));
                    const extractPath = path.join(scenePath, 'images');

                    // Assuming the shell script is located in the scripts folder
                    const scriptPath = path.join(__dirname, '../../scripts', 'process_images.sh');

                    // Assuming you are using child_process to execute the shell script
                    const { spawn } = require('child_process');
                    console.log(`preprocess image script:${scriptPath}, scene:${scenePath}`);
                    const shell = spawn('bash', [scriptPath, scenePath]);

                    shell.stdout.on('data', (data: any) => {
                        console.log(`Preprocess image output: ${data}`);
                    });

                    shell.stderr.on('data', (data: any) => {
                        const message = data.toString();
                        if (message.toLowerCase().includes('error')) {
                            console.error(`Preprocess image error: ${message}`);
                        } else {
                            console.log(`Preprocess image message: ${message}`);
                        }
                    });

                    shell.on('close', (code: any) => {
                        console.log(`Preprocess image exited with code ${code}`);
                        if (code === 0) {
                            const extractedImages = fs.readdirSync(extractPath);
                            // Send response with list of extracted images
                            res.json({ extractedImages });
                        } else {
                            res.status(500).send('Error preprocess image.');
                        }
                    });
                } else if (['video/mp4', 'video/avi', 'video/mpeg', 'video/quicktime', 'video/x-ms-wmv', 'video/x-msvideo', 'video/x-flv', 'video/webm', 'video/ogg'].includes(req.file.mimetype)) {
                    const scenePath = path.join('scenes', req.file.filename);
                    // Assuming the shell script is located in the scripts folder
                    const scriptPath = path.join(__dirname, '../../scripts', 'process_video.sh');
                    console.log(`preprocess video script:${scriptPath}, filename:${scenePath}`);

                    // Assuming you are using child_process to execute the shell script
                    const { spawn } = require('child_process');
                    const shell = spawn('bash', [scriptPath, scenePath, req.body.maxFrames]);

                    shell.stdout.on('data', (data: any) => {
                        console.log(`Preprocess video output: ${data}`);
                    });

                    shell.stderr.on('data', (data: any) => {
                        const message = data.toString();
                        if (message.toLowerCase().includes('error')) {
                            console.error(`Preprocess video error: ${message}`);
                        } else {
                            console.log(`Preprocess video message: ${message}`);
                        }
                    });

                    shell.on('close', (code: any) => {
                        console.log(`Preprocess video exited with code ${code}`);
                        if (code === 0) {
                            console.log('Video file processed successfully.');
                            res.json({ filePath: uploadedFilePath });
                        } else {
                            res.status(500).send('Error preprocess video.');
                        }
                    });
                } else {
                    return res.status(400).send('The file format is not supported.');
                }
            } else {
                return res.status(400).send('No file was uploaded.');
            }
        });

        // Endpoint to get list of uploaded scene files
        this.app.get('/update_scene_list', (req, res) => {
            const fs = require('fs');
            const path = require('path');

            // Define the directory to scan
            const directoryPath = 'scenes/';

            // Use a Set to store unique scene IDs
            let sceneSets = new Set();

            // Read the contents of the directory
            fs.readdir(directoryPath, (err: NodeJS.ErrnoException | null, files: string[]) => {
                if (err) {
                    console.error("Could not list the directory.", err);
                    res.status(500).send('Unable to scan directory.');
                    return;
                }

                files.forEach(file => {
                    const fullPath = path.join(directoryPath, file);
                    try {
                        // Check if the item is a file
                        if (fs.statSync(fullPath).isFile()) {
                            // Remove the file extension and add the scene to the Set
                            const scene = file.substring(0, file.lastIndexOf('.')) || file;
                            sceneSets.add(scene);
                        } else if (fs.statSync(fullPath).isDirectory()) {
                            // If the item is a directory, add the directory name to the Set
                            sceneSets.add(file);
                        }
                    } catch (error) {
                        console.error(`Error processing file/directory ${file}:`, error);
                    }
                });

                // Convert the Set to an Array and send it as JSON
                res.json([...sceneSets]);
            });
        });

        this.app.get('/get_media_info/:scenename', async (req, res) => {
            const scenename = req.params.scenename;
            const uploadsDir = path.join(__dirname, '../..', 'scenes');
            let mediaInfo: {
                video: string | null;
                images: string[];
            } = { video: null, images: [] };

            try {
                const filesAndDirs = await readdir(uploadsDir);

                // Check for a video file matching the scenename
                var videoExtensions = ['.mp4', '.avi', '.mkv', '.mov', '.wmv'];
                const videoFile = filesAndDirs.find(file => file.startsWith(scenename) && file.endsWith('.mp4'));
                if (videoFile) {
                    mediaInfo.video = path.join('scenes', videoFile);
                }

                // Check if there's a directory matching the scenename and list images if it exists
                if (filesAndDirs.includes(scenename)) {
                    const imagesDir = path.join(uploadsDir, scenename, 'images');
                    const imageFiles = await readdir(imagesDir);
                    mediaInfo.images = imageFiles.filter(file => /\.(jpg|jpeg|png)$/i.test(file))
                                                   .map(image => path.join('scenes', scenename, 'images', image));
                }
                res.json(mediaInfo);
            } catch (error) {
                console.error('Failed to fetch media info:', error);
                res.status(500).send('Internal Server Error');
            }
        });

        // Custom route to invoke preprocess script
        this.app.get('/run_preprocessing', (req, res) => {
            const { scene } = req.query;
            const scenePath = path.join('scenes', String(scene))
            // Assuming the shell script is located in the scripts folder
            const scriptPath = path.join(__dirname, '../../scripts', 'process_colmap.sh');

            // Assuming you are using child_process to execute the shell script
            const { spawn } = require('child_process');
            console.log(`preprocess image script:${scriptPath}, scenePath:${scenePath}, scene:${scene}`);
            const shell = spawn('bash', [scriptPath, String(scenePath)]);

            shell.stdout.on('data', (data: any) => {
                console.log(`Preprocess image output: ${data}`);
            });

            shell.stderr.on('data', (data: any) => {
                const message = data.toString();
                if (message.toLowerCase().includes('error')) {
                    console.error(`Preprocess image error: ${message}`);
                } else {
                    console.log(`Preprocess image message: ${message}`);
                }
            });

            shell.on('close', (code: any) => {
                console.log(`Preprocess image exited with code ${code}`);
                if (code === 0) {
                    res.status(200).send('Preprocess image executed successfully.');
                } else {
                    res.status(500).send('Error preprocess image.');
                }
            });
        });


        // Endpoint to run the shell script
        this.app.get('/run_training', (req, res) => {
            const { scene, iteration } = req.query;

            const defaultModelPath = path.join(__dirname, '../../../gaussian-splatting/'); // Replace this with the actual absolute path to your model1 directory
            const modelPathArgIndex = process.argv.indexOf('--modelPath');
            const modelPath = modelPathArgIndex !== -1 ? process.argv[modelPathArgIndex + 1] : defaultModelPath;

            // Construct the full path to the train.py script
            const scenePath = path.join('scenes', String(scene))
            console.log(`run_training scene:${scene}, model path:${modelPath}, iteration: ${iteration}`);
            const train_script = path.join(modelPath, 'train.py');
            const scriptPath = path.join(__dirname, '../../scripts', 'run_train.sh');

            // Assuming you are using child_process to execute the shell script
            const { spawn } = require('child_process');

            console.log(`train script:${train_script}`);

            // Execute the shell script with the modified modelPath
            const shell = spawn('bash', [scriptPath, train_script, scenePath, iteration]);

            let output = ''; // Variable to accumulate output data
            shell.stdout.on('data', (data: any) => {
                console.log(`Run trainning output: ${data}`);
                output += data.toString(); // Accumulate the output data
            });

            shell.stderr.on('data', (data: any) => {
                const message = data.toString();
                if (message.toLowerCase().includes('error')) {
                    console.error(`Run trainning error: ${message}`);
                } else {
                    console.log(`Run trainning successfully: ${message}`);
                }
            });

            shell.on('close', (code: any) => {
                console.log(`Run trainning exited with code ${code}`);

                const latestModelPath = output;

                if (code === 0) {
                    console.log("latestModelPath:", latestModelPath);
                    res.status(200).json({ latestModelPath, message: 'Run training successfully.' });
                } else {
                    res.status(500).json({ message: 'Error executing run training.' });
                }
            });

        });

        // Custom route to invoke preprocess script
        this.app.get('/update_gaussiansplats', (req, res) => {
            const { scene } = req.query;
            const scenePath = path.join('scenes', String(scene))
            // Assuming the shell script is located in the scripts folder
            const scriptPath = path.join(__dirname, '../../scripts', 'update_models.sh');

            // Assuming you are using child_process to execute the shell script
            const { spawn } = require('child_process');
            console.log(`preprocess image script:${scriptPath}, scene:${scene}`);
            const shell = spawn('bash', [scriptPath, String(scenePath)]);

            shell.stdout.on('data', (data: any) => {
                console.log(`Update model output: ${data}`);
            });

            shell.stderr.on('data', (data: any) => {
                const message = data.toString();
                if (message.toLowerCase().includes('error')) {
                    console.error(`Update model error: ${message}`);
                } else {
                    console.log(`Update model message: ${message}`);
                }
            });

            shell.on('close', (code: any) => {
                console.log(`Update model exited with code ${code}`);
                if (code === 0) {
                    res.status(200).send('Update model successfully.');
                } else {
                    res.status(500).send('Update model.');
                }
            });
        });

        this.server = new http.Server(this.app)
    }

    public Start() {
        this.server.listen(this.port, () => {
            console.log(`Server listening on port ${this.port}.`)
        })
    }
}

new App(port).Start()

import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls'
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader';
import { MTLLoader } from 'three/examples/jsm/loaders/MTLLoader';
import * as dat from 'dat.gui';

const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000)
camera.position.z = 2

const renderWidth = 800
const renderHeight = 600

const renderer = new THREE.WebGLRenderer()
renderer.setSize(renderWidth, renderHeight)

document.body.appendChild(renderer.domElement)

const controls = new OrbitControls(camera, renderer.domElement)

// Listen for button click to load the model
document.getElementById('loadObjModel')!.addEventListener('click', () => {
    var selectedScene = document.querySelector('#sceneList a.selected');
    if (selectedScene) {
      console.log('get model path:', selectedScene.textContent);
      const sceneName = (selectedScene.textContent as string);
      loadModel(sceneName);
    } else {
      alert('No file selected.');
    }
});

const scene = initializeScene();

function initializeScene() {
    const scene = new THREE.Scene();

    // Setting the background color of the scene
    scene.background = new THREE.Color(0xaaaaaa); // Light grey background

    const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
    camera.position.z = 2;

    //const renderer = new THREE.WebGLRenderer();
    //renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setSize(renderWidth, renderHeight)

    document.body.appendChild(renderer.domElement);

    // Adding ambient light
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.5); // soft white light
    scene.add(ambientLight);

    // Additional directional light
    const directionalLight = new THREE.DirectionalLight(0xffffff, 0.5);
    directionalLight.position.set(1, 1, 1);
    scene.add(directionalLight);

    return scene;
}

function drawAxes(length = 100) {
    // Create axes helper
    const axesHelper = new THREE.AxesHelper(length);
    scene.add(axesHelper);
}

renderer.domElement.addEventListener('click', function(event) {
    // Check if the left mouse button was clicked
    if (event.button === 0) { // 0 is the button index for the left mouse button
        moveModel();
    }
}, false);


interface RotationControls {
    rotateX: number;
    rotateY: number;
    rotateZ: number;
}
interface MovementControls {
    moveX: number;
    moveY: number;
    moveZ: number;
}
let currentLoadedObject: any;
let gui: dat.GUI | undefined;
let movementControls: MovementControls;
let rotationControls: RotationControls;
let isDragging = false;
let previousMousePosition = {
    x: 0,
    y: 0
};

const yAxis = new THREE.Vector3(0, 1, 0);
const xAxis = new THREE.Vector3(1, 0, 0);

renderer.domElement.addEventListener('mousedown', function(e) {
    isDragging = true;
    previousMousePosition = { x: e.clientX, y: e.clientY };
});

renderer.domElement.addEventListener('mousemove', handleMouseMove);

document.addEventListener('mouseup', function() {
    isDragging = false;
});

function moveModel() {
    if (currentLoadedObject && scene) {
        // Use movement controls to adjust the position
        currentLoadedObject.position.x += movementControls.moveX;
        currentLoadedObject.position.y += movementControls.moveY;
        currentLoadedObject.position.z += movementControls.moveZ;
    }
}

function handleMouseMove(e: MouseEvent) {
    if (!isDragging || !currentLoadedObject) return;

    const deltaX = e.clientX - previousMousePosition.x;
    const deltaY = e.clientY - previousMousePosition.y;

    // Rotation speed factors
    const rotationSpeedY = 0.01; // Adjust based on sensitivity preference for Y-axis
    const rotationSpeedX = 0.01; // Adjust based on sensitivity preference for X-axis

    // Rotate around Y-axis (yaw) - unrestricted
    rotateAroundObjectAxis(currentLoadedObject, yAxis, deltaX * rotationSpeedY);

    // Rotate around X-axis (pitch) - restricted
    // Here you might want to implement logic to restrict total rotation around the X-axis
    rotateAroundObjectAxis(currentLoadedObject, xAxis, deltaY * rotationSpeedX);

    previousMousePosition = { x: e.clientX, y: e.clientY };
}

function rotateAroundObjectAxis(object: THREE.Object3D, axis: THREE.Vector3, radians: number) {
    let quaternion = new THREE.Quaternion();
    quaternion.setFromAxisAngle(axis, radians); // 'axis' is a THREE.Vector3, 'radians' is the rotation amount
    object.quaternion.multiply(quaternion);
}

// Function to load the model
function loadModel(sceneName: string) {
    // Check if there is a previously loaded object and remove it from the scene
    if (currentLoadedObject !== null) {
        scene.remove(currentLoadedObject);
        currentLoadedObject = null; // Reset the variable
    }

    const modelPath = `${sceneName}/obj/`;
    const mtlLoader = new MTLLoader();

    mtlLoader.setPath(modelPath); // Set the path to the directory containing your .mtl and .obj files
    mtlLoader.load(`${sceneName}.mtl`, function(materials) {
        materials.preload(); // Preload the materials

        console.log("load scene:", sceneName);
        console.log("model path:", modelPath);
        // Create a new OBJLoader
        const objLoader = new OBJLoader();
        objLoader.setMaterials(materials); // Set the materials to be used by the OBJ model
        objLoader.setPath(modelPath); // Set the path to the directory containing your .mtl and .obj files
        console.log("model path:", modelPath);
        console.log("scene name", sceneName);
        objLoader.load(`${sceneName}.obj`, function(object) {
            currentLoadedObject = object; // Keep track of the loaded object

            if (!gui) {
                gui = new dat.GUI();
                rotationControls = {
                    rotateX: 0,
                    rotateY: 0,
                    rotateZ: 0
                };
                movementControls = {
                    moveX: 0,
                    moveY: 0,
                    moveZ: 0
                };

                // Rotation controls
                gui.add(rotationControls, 'rotateX', 0, Math.PI * 2);
                gui.add(rotationControls, 'rotateY', 0, Math.PI * 2);
                gui.add(rotationControls, 'rotateZ', 0, Math.PI * 2);

                // Movement controls
                gui.add(movementControls, 'moveX', -1, 1);
                gui.add(movementControls, 'moveY', -1, 1);
                gui.add(movementControls, 'moveZ', -1, 1);
            } else {
                // Reset controls if GUI already exists
                rotationControls.rotateX = 0;
                rotationControls.rotateY = 0;
                rotationControls.rotateZ = 0;
                movementControls.moveX = 0;
                movementControls.moveY = 0;
                movementControls.moveZ = 0;
            }
            scene.add(object); // Add the loaded object to the scene
            object.position.set(0, 0, 0);
            object.scale.set(0.15, 0.15, 0.15);

            const light = new THREE.AmbientLight(0xffffff, 1); // Soft white light
            scene.add(light);

            controls.minPolarAngle = 0; // radians (0 = top)
            controls.maxPolarAngle = 2 * Math.PI; // radians (Math.PI = bottom)

            // Removing limits on azimuthal angles to allow full rotation around the object
            controls.minAzimuthAngle = -Infinity; // radians
            controls.maxAzimuthAngle = Infinity; // radians

            animate(object);
            // Draw axes after adding the object
            drawAxes();
        }, function(xhr) {
                // Progress callback
                if (xhr.lengthComputable) {
                    const percentComplete = xhr.loaded / xhr.total * 100;
                    console.log(percentComplete + '% loaded');
                }
        }, function(error) {
            // Error callback
            console.error('An error occurred while loading the model:', error);
            const errorMessageElement = document.getElementById('errorMessage');
            if (errorMessageElement) {
                errorMessageElement.textContent = 'Failed to load the model. Please check the console for more details.';
            }
        });
    });
}

window.addEventListener('resize', onWindowResize, false)
function onWindowResize() {
    camera.aspect = window.innerWidth / window.innerHeight
    camera.updateProjectionMatrix()
    //renderer.setSize(window.innerWidth, window.innerHeight)
    renderer.setSize(renderWidth, renderHeight)

    render()
}

function animate(objModel: THREE.Object3D | null) {
    requestAnimationFrame(() => animate(objModel));
    // Check if the model is loaded
    if (objModel && rotationControls) {
        // Apply rotation based on GUI controls
        objModel.rotation.x = rotationControls.rotateX;
        objModel.rotation.y = rotationControls.rotateY;
        objModel.rotation.z = rotationControls.rotateZ;
    }
    render()
}

function render() {
    renderer.render(scene, camera)
}

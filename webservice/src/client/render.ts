import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls'
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader';
import { MTLLoader } from 'three/examples/jsm/loaders/MTLLoader';


const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000)
camera.position.z = 2

const renderWidth = 800
const renderHeight = 600

const renderer = new THREE.WebGLRenderer()
//renderer.setSize(window.innerWidth, window.innerHeight)
renderer.setSize(renderWidth, renderHeight)

document.body.appendChild(renderer.domElement)

const controls = new OrbitControls(camera, renderer.domElement)

// Listen for button click to load the model
document.getElementById('loadModelButton')!.addEventListener('click', () => {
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

    const renderer = new THREE.WebGLRenderer();
    //renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setSize(renderWidth, renderHeight)

    document.body.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);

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


let currentLoadedObject: any;
// Function to load the model
function loadModel(sceneName: string) {
    // Check if there is a previously loaded object and remove it from the scene
    if (currentLoadedObject !== null) {
        scene.remove(currentLoadedObject);
        currentLoadedObject = null; // Reset the variable
    }

    const modelPath = `obj/${sceneName}/`;
    const mtlLoader = new MTLLoader();

    mtlLoader.setPath(modelPath); // Set the path to the directory containing your .mtl and .obj files
    mtlLoader.load(`${sceneName}.mtl`, function(materials) {
        materials.preload(); // Preload the materials

        // Create a new OBJLoader
        const objLoader = new OBJLoader();
        objLoader.setMaterials(materials); // Set the materials to be used by the OBJ model
        objLoader.setPath(modelPath); // Set the path to the directory containing your .mtl and .obj files
        console.log("model path:", modelPath);
        console.log("scene name", sceneName);
        objLoader.load(`${sceneName}.obj`, function(object) {
            currentLoadedObject = object; // Keep track of the loaded object
            scene.add(object); // Add the loaded object to the scene
            object.position.set(0, 0, 0);
            object.scale.set(0.15, 0.15, 0.15);

            const light = new THREE.AmbientLight(0xffffff, 1); // Soft white light
            scene.add(light);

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
    if (objModel) {
        // Apply rotation to the model
        objModel.rotation.x += 0.001;
        objModel.rotation.y += 0.001;
        //objModel.rotation.z += 0.001;

    }
    controls.update()

    render()
}

function render() {
    renderer.render(scene, camera)
}

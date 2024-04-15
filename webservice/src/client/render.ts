import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls'
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader';
import { MTLLoader } from 'three/examples/jsm/loaders/MTLLoader';

const scene = new THREE.Scene()

const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000)
camera.position.z = 2

const renderer = new THREE.WebGLRenderer()
renderer.setSize(window.innerWidth, window.innerHeight)
document.body.appendChild(renderer.domElement)

const controls = new OrbitControls(camera, renderer.domElement)

const box = new THREE.BoxGeometry()
const material = new THREE.MeshBasicMaterial({
    color: 0xff00ff,
    wireframe: true,
})

const cube = new THREE.Mesh(box, material)
scene.add(cube)

let objModel: THREE.Object3D | null = null;

// Create a new MTLLoader
const mtlLoader = new MTLLoader();
mtlLoader.setPath('../obj/monk/'); // Set the path to the directory containing your .mtl and .obj files
mtlLoader.load('monk.mtl', function(materials) {
    materials.preload(); // Preload the materials

    // Create a new OBJLoader
    const objLoader = new OBJLoader();
    objLoader.setMaterials(materials); // Set the materials to be used by the OBJ model
    objLoader.setPath('../obj/monk/'); // Set the path to the directory containing your .mtl and .obj files
    objLoader.load('monk.obj', function(object) {
        objModel = object; // Assuming 'objModel' is a variable in your scope to hold the loaded model
        scene.add(object); // Add the loaded object to the scene
        object.position.set(0, 0, 0);
        objModel.scale.set(0.1, 0.1, 0.1);

        const light = new THREE.AmbientLight(0xffffff, 1); // Soft white light
        scene.add(light);
    }, function(xhr) {
        console.log((xhr.loaded / xhr.total * 100) + '% loaded'); // Optional: Progress callback
    }, function(error) {
        console.log('An error happened'); // Optional: Error callback
    });
});

window.addEventListener('resize', onWindowResize, false)
function onWindowResize() {
    camera.aspect = window.innerWidth / window.innerHeight
    camera.updateProjectionMatrix()
    renderer.setSize(window.innerWidth, window.innerHeight)
    render()
}

function animate() {
    requestAnimationFrame(animate)
    // Check if the model is loaded
    if (objModel) {
        // Apply rotation to the model
        objModel.rotation.x += 0.01;
        objModel.rotation.y += 0.01;
    }
    cube.rotation.x += 0.01
    cube.rotation.y += 0.01

    controls.update()

    render()
}

function render() {
    renderer.render(scene, camera)
}
animate()

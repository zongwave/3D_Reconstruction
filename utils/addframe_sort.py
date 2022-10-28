import json
import math
import numpy as np
from pprint import pprint


def eulerAngles2rotationMat(theta, format='degree'):
    """
    Calculates Rotation Matrix given euler angles.
    :param theta: 1-by-3 list [rx, ry, rz] angle in degree
    :return:
    RPY角，是ZYX欧拉角，依次 绕定轴XYZ转动[rx, ry, rz]
    """
    if format == "degree":
        theta = [i * math.pi / 180.0 for i in theta]

    R_x = np.array([[1, 0, 0],
                    [0, math.cos(theta[0]), -math.sin(theta[0])],
                    [0, math.sin(theta[0]), math.cos(theta[0])]
                    ])

    R_y = np.array([[math.cos(theta[1]), 0, math.sin(theta[1])],
                    [0, 1, 0],
                    [-math.sin(theta[1]), 0, math.cos(theta[1])]
                    ])

    R_z = np.array([[math.cos(theta[2]), -math.sin(theta[2]), 0],
                    [math.sin(theta[2]), math.cos(theta[2]), 0],
                    [0, 0, 1]
                    ])
    R = np.dot(R_z, np.dot(R_y, R_x))
    return R


# Checks if a matrix is a valid rotation matrix.
def isRotationMatrix(R):
    Rt = np.transpose(R)
    shouldBeIdentity = np.dot(Rt, R)
    I = np.identity(3, dtype=R.dtype)
    n = np.linalg.norm(I - shouldBeIdentity)
    return n < 1e-6


# Calculates rotation matrix to euler angles
# The result is the same as MATLAB except the order
# of the euler angles ( x and z are swapped ).
def rotationMatrixToEulerAngles(R):
    assert (isRotationMatrix(R))

    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])

    singular = sy < 1e-6

    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0

    return np.array([x, y, z])

def getNewView(ang,trans, file, nviewnum,all_synthesis=False):

    new_rotation = []
    new_trans = []
    for i in range(len(ang)-1):
        # print(i)
        print(i,ang[i],ang[i+1])
        assert ang[i][2] < ang[i + 1][2]
        # print(1,np.array(ang[i]).dot(180/np.pi))
        if all_synthesis:
            new_rotation.append(eulerAngles2rotationMat([ang[i][0],ang[i][1],ang[i][2]], format='nodegree'))
            new_trans.append([trans[i][0],trans[i][1],trans[i][2]])
        for j in range(1,nviewnum+1):
            new_rot_x = ang[i + 1][0] * j / (nviewnum + 1) + ang[i][0] * (1 - j / (nviewnum + 1))
            new_rot_y = ang[i + 1][1] * j / (nviewnum + 1) + ang[i][1] * (1 - j / (nviewnum + 1))
            new_rot_z = ang[i + 1][2] * j / (nviewnum + 1) + ang[i][2] * (1 - j / (nviewnum + 1))
            new_ang=[new_rot_x,new_rot_y,new_rot_z]
            new_rotation.append(eulerAngles2rotationMat(new_ang, format='nodegree'))

            # new_ang = [(ang[i][0] + ang[i + 1][0]) / 2, (ang[i][1] + ang[i + 1][1]) / 2, (ang[i][2] + ang[i + 1][2]) / 2]
            new_trans_x = trans[i + 1][0] * j / (nviewnum + 1) + trans[i][0] * (1 - j / (nviewnum + 1))
            new_trans_y = trans[i + 1][1] * j / (nviewnum + 1) + trans[i][1] * (1 - j / (nviewnum + 1))
            new_trans_z = trans[i + 1][2] * j / (nviewnum + 1) + trans[i][2] * (1 - j / (nviewnum + 1))
            new_trans.append([new_trans_x, new_trans_y, new_trans_z])
            # print(2,np.array(new_ang).dot(180/np.pi))
    if all_synthesis:
        new_rotation.append(eulerAngles2rotationMat([ang[len(ang)-1][0], ang[len(ang)-1][1], ang[len(ang)-1][2]], format='nodegree'))
        new_trans.append([trans[len(ang)-1][0], trans[len(ang)-1][1], trans[len(ang)-1][2]])
    # print(1, np.array(ang[11]).dot(180 / np.pi))
    # pprint(np.array(new_rotation))
    # pprint(np.array(new_trans))
    new_rotation=np.array(new_rotation)
    new_trans=np.array(new_trans)
    new_trans.resize(new_rotation.shape[0],3,1)
    print(new_rotation.shape,new_trans.shape)
    transform_matrix=np.concatenate((new_rotation,new_trans),axis=2)
    print(np.array([[[0.0,0.0,0.0,1.0]]]*new_rotation.shape[0]).shape)
    transform_matrix=np.concatenate((transform_matrix,np.array([[[0.0,0.0,0.0,1.0]]]*new_rotation.shape[0])),axis=1)
    print(transform_matrix.shape)
    print(new_rotation[0],'#\n',new_trans[0],'#\n',transform_matrix[0])
    out = {
        "frames": [],
    }
    for c2w in transform_matrix:
        frame={"transform_matrix": c2w.tolist()}
        out["frames"].append(frame)
    file["frames"]=out["frames"]
    with open('./transforms_test.json', "w") as outfile:
        json.dump(file, outfile, indent=2)
if __name__ == '__main__':
    num=2
    with open("transforms_train.json") as ijson:
        f=json.load(ijson)
    frames=f["frames"]
    np.set_printoptions(suppress=True, threshold=1,precision=3)
    tmp=[]
    tmp2=[]
    for frame in frames:
        rotation = np.array(frame["transform_matrix"])[:3, :3]
        trans = np.array(frame["transform_matrix"])[:3, 3]
        # print(rotation)
        # print(rotationMatrixToEulerAngles(rotation),trans)
        tmp.append(rotationMatrixToEulerAngles(rotation))
        tmp2.append(trans)
        # transform_matrix=np.linalg.inv(np.array(frame["transform_matrix"]))
        # rotation=transform_matrix[:3,:3]
        # trans=transform_matrix[:3,3]
        # pprint(rotationMatrixToEulerAngles(rotation))
        # print()
    tmp=np.array(tmp)
    tmp2=np.array(tmp2)
    argtmp=np.argsort(tmp[:,2])
    tmp=tmp[argtmp,:]
    tmp2=tmp2[argtmp]
    print(tmp)
    # print(rs)
    # pos = np.array([1,1,1])
    order = argtmp
    getNewView(tmp.tolist(), tmp2.tolist(), f, num, True,)
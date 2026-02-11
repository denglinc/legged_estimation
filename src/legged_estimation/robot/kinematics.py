r"""
Contact-point positions and Jacobians relative to the IMU frame B over every joint on the kinematic chain between B and
each contact.

The model is the URDF with a fixed base (pinocchio, joints mapped to the sensor order by name). With I the IMU frame
and C a contact frame, both placed in the model's root frame O (the URDF root link, not the world), and Jv, Jw their
LOCAL_WORLD_ALIGNED linear and angular frame Jacobians, all expressed in O:

    y = R_OI^\top (p_C - p_I)                                  the contact point in B, m
    J = R_OI^\top (Jv_C - Jv_I) + [y]_\times R_OI^\top Jw_I    dy/dq over all joints, sensor order, m/rad

I is the URDF's IMU frame turned by the unit's mounting (urdf_model), so y and J are in the axes the IMU reads in.
When the IMU frame is fixed to the root (B1: imu_link on trunk, zero origin), R_OI = I, p_I = 0 and J_I = 0 exactly,
and y and J are the contact frame's own placement and Jacobian bit for bit. A joint not on the chain from the IMU frame
to the contact, the symmetric difference of the two frames' supports, has a zero column, set exactly: for a joint that
moves both frames the difference above cancels only to rounding. Point contacts only: a flat contact raises.
"""

from __future__ import annotations

import numpy as np
import pinocchio as pin

from legged_estimation.robot.description import RobotDescription


def urdf_model(robot: RobotDescription, root: pin.JointModel | None = None) -> pin.Model:
    """
    Builds the Pinocchio model from robot.urdf with the IMU frame rotated by robot.imu_rpy_rad.
    Args:
        - robot: robot description
        - root: optional root joint model (default: fixed base)
    Returns:
        - model: Pinocchio kinematic/dynamic model
    """
    model = pin.buildModelFromUrdf(str(robot.urdf)) if root is None else pin.buildModelFromUrdf(str(robot.urdf), root)
    if not model.existFrame(robot.imu_frame):
        raise ValueError(f"imu_frame {robot.imu_frame!r} is not a frame of {robot.urdf.name}")
    if any(robot.imu_rpy_rad):
        imu = model.getFrameId(robot.imu_frame)
        frame = model.frames[imu]
        frame.placement = frame.placement * pin.SE3(pin.rpy.rpyToMatrix(*robot.imu_rpy_rad), np.zeros(3))
        model.frames[imu] = frame
    return model


def frame_at_root(robot: RobotDescription, frame: str) -> bool:
    """
    Checks whether frame is rigidly attached to the URDF root link with identity placement.
    Args:
        - robot: robot description
        - frame: URDF frame name
    Returns:
        - at_root: True if parentJoint == 0 and placement is identity
    """
    model = urdf_model(robot)
    if not model.existFrame(frame):
        raise ValueError(f"{frame!r} is not a frame of {robot.urdf.name}")
    f = model.frames[model.getFrameId(frame)]
    return f.parentJoint == 0 and f.placement.isIdentity()


class Kinematics:
    """
    Forward kinematics y_i(q) and Jacobians dy_i/dq of point contacts relative to the IMU frame B.
    """

    def __init__(self, robot: RobotDescription):
        for c in robot.contacts:
            if c.kind != "point":
                raise ValueError(f"contact {c.name}: kind {c.kind!r} is not implemented (point contacts only)")
        self.robot = robot
        self.model = urdf_model(robot)
        names_pin = list(self.model.names)[1:]  # skip "universe"
        if sorted(names_pin) != sorted(robot.joint_names):
            raise ValueError(f"the URDF must expose exactly the logged joints (fix the others in "
                             f"robots/{robot.name}/): only in the URDF "
                             f"{sorted(set(names_pin) - set(robot.joint_names))}, "
                             "only in joint_names "
                             f"{sorted(set(robot.joint_names) - set(names_pin))}")
        multi = [n for n in names_pin if self.model.joints[self.model.getJointId(n)].nq != 1
                 or self.model.joints[self.model.getJointId(n)].nv != 1]
        if multi:
            raise ValueError(f"every joint must have one degree of freedom; {multi} do not")
        sensor_index = {n: i for i, n in enumerate(robot.joint_names)}
        # q_pin = q_sensor[pin_of_sensor]; a Jacobian column idx_v of joint n goes to sensor column sensor_index[n].
        self.pin_of_sensor = np.array([sensor_index[n] for n in names_pin])
        self.sensor_column = np.empty(self.model.nv, dtype=int)
        for n in names_pin:
            self.sensor_column[self.model.joints[self.model.getJointId(n)].idx_v] = sensor_index[n]
        self.imu_id = self.model.getFrameId(robot.imu_frame)
        self.contact_ids = []
        for c in robot.contacts:
            for f in (c.frame, c.offset_frame):
                if not self.model.existFrame(f):
                    raise ValueError(f"contact {c.name}: {f!r} is not a frame of {robot.urdf.name}")
            frame = self.model.frames[self.model.getFrameId(c.frame)]
            axes = self.model.frames[self.model.getFrameId(c.offset_frame)]
            if frame.parentJoint != axes.parentJoint:
                raise ValueError(f"contact {c.name}: {c.frame} and {c.offset_frame} are not on the same joint")
            offset = axes.placement.rotation @ np.asarray(c.offset_m, dtype=float)
            placement = pin.SE3(frame.placement.rotation, frame.placement.translation + offset)
            contact = pin.Frame(f"{c.name}_contact", frame.parentJoint, self.model.getFrameId(c.frame), placement,
                                pin.FrameType.OP_FRAME)
            self.contact_ids.append(self.model.addFrame(contact))
        # the joints between the IMU frame and each contact: on the support of exactly one of the two frames
        imu_support = set(self.model.supports[self.model.frames[self.imu_id].parentJoint])
        self.off_path = []
        for fid in self.contact_ids:
            path = (imu_support ^ set(self.model.supports[self.model.frames[fid].parentJoint])) - {0}
            off = np.ones(self.model.nv, dtype=bool)
            off[[self.model.joints[j].idx_v for j in path]] = False
            self.off_path.append(off)
        self.data = self.model.createData()

    def contacts(self, q_joint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Evaluates y_i = R_OI^\top (p_{C_i} - p_I) and J_i = dy_i/dq in the IMU frame B at one joint configuration.
        Args:
            - q_joint: joint angles in sensor order, rad, shape (n_joints,)
        Returns:
            - y: contact positions in B, m, shape (m, 3)
            - J: contact position Jacobians dy_i/dq in sensor order, m/rad, shape (m, 3, n_joints)
        """
        q = np.asarray(q_joint, dtype=float)[self.pin_of_sensor]
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        oMi = self.data.oMf[self.imu_id]
        R_IO = oMi.rotation.T  # (3, 3)
        p_I = oMi.translation  # (3,)
        J_I = pin.getFrameJacobian(self.model, self.data, self.imu_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        m, n = len(self.contact_ids), self.model.nv
        y = np.empty((m, 3))
        J = np.zeros((m, 3, n))
        for i, fid in enumerate(self.contact_ids):
            y[i] = R_IO @ (self.data.oMf[fid].translation - p_I)  # (3,)
            J_C = pin.getFrameJacobian(self.model, self.data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            J_pin = R_IO @ (J_C[:3] - J_I[:3]) + pin.skew(y[i]) @ (R_IO @ J_I[3:])  # (3, n_joints)
            J_pin[:, self.off_path[i]] = 0.0
            J[i][:, self.sensor_column] = J_pin
        return y, J

    def contacts_log(self, q_joint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Evaluates contacts across a time series of T joint configurations.
        Args:
            - q_joint: joint angles in sensor order, rad, shape (T, n_joints)
        Returns:
            - y: contact positions in B, m, shape (T, m, 3)
            - J: contact position Jacobians dy_i/dq in sensor order, m/rad, shape (T, m, 3, n_joints)
        """
        steps = len(q_joint)
        m, n = len(self.contact_ids), self.model.nv
        y = np.empty((steps, m, 3))
        J = np.empty((steps, m, 3, n))
        for k in range(steps):
            y[k], J[k] = self.contacts(q_joint[k])
        return y, J

import numpy as np
import matplotlib.pyplot as plt
from rk import solve_ivp
from descent import (state_deriv_titan, hit_titan, initial_state, R, GM)

def v_circular(r):
    return np.sqrt(GM / r)

def click_to_angle(tkx, tky, x0, y0):
    x = tkx - x0
    y = y0 - tky
    return np.arctan2(y, x)

def landing_angle(theta_burn, dv3, r_c, t0, dt = 1, return_traj=False):
    v_c = v_circular(r_c)
    z = np.array([r_c * np.cos(theta_burn), r_c * np.sin(theta_burn), -v_c * np.sin(theta_burn),v_c * np.cos(theta_burn)])
    z = apply_burn(z, dv3)
    t5, z5 = solve_ivp(state_deriv_titan, t0, t0 + 40000, dt, z[:, np.newaxis], stop = hit_titan)
    phi = np.arctan2(z5[1, -1], z5[0, -1])
    if return_traj:
        return phi, z5      # angle AND trajectory
    return phi              # just the angle

def error_theta(theta_burn, target_angle, dv3, r_c, t0, dt):
    error = landing_angle(theta_burn, dv3, r_c, t0, dt) - target_angle
    if error > np.pi:
        error = error - 2 * np.pi
    elif error < -np.pi:
        error = error + 2 * np.pi
    return error

def find_theta_burn(target_angle, dv3, r_c, t0, dt = 1, tol = 1e-6, max_iter = 20):
    theta0 = target_angle - np.radians(86)
    theta1 = target_angle - np.radians(87)
    error0 = error_theta(theta0, target_angle,dv3, r_c, t0, dt)
    error1 = error_theta(theta1, target_angle,dv3, r_c, t0, dt)
    for i in range(max_iter):
        theta2 = theta1 - error1 * ((theta1 - theta0)/(error1 - error0))
        theta0 = theta1
        theta1 = theta2
        error0 = error1
        error1 = error_theta(theta2, target_angle,dv3, r_c, t0, dt)
        if abs(error1) < tol:
            break
    return theta2 % (2 * np.pi)

def apply_burn(z, dv):
    z_new = z.copy() 
    v = np.sqrt(z[2]**2 + z[3]**2)
    v_hat = (z[2]/v, z[3]/v)
    z_new[2] += dv * v_hat[0]
    z_new[3] += dv * v_hat[1]
    return z_new

def passed_periapsis(t, z):
    return z[0]*z[2] + z[1]*z[3] > 0

def passed_apoapsis(t, z):
    return z[0]*z[2] + z[1]*z[3] < 0 

def dv_raise_periapsis(z, r_p):
    r_a = np.sqrt(z[0]**2 + z[1]**2)
    v_needed = np.sqrt(GM * (2/r_a - 2/(r_a + r_p)))
    dv1 = v_needed - np.sqrt(z[2]**2 + z[3]**2)
    return dv1

def dv_circularise(z):
    r = np.sqrt(z[0]**2 + z[1]**2)
    dv2 = v_circular(r) - np.sqrt(z[2]**2 + z[3]**2)
    return dv2

def wrap_angle(a):
    # wrap an angle into [-pi, pi)
    return (a + np.pi) % (2*np.pi) - np.pi


def full_mission(target_angle, beta=np.radians(4.883374480677808), r_park=R + 1000e3, dv3=-200, dt=1):
    """Runs the whole mission and lands at target_angle (rad, measured from +x axis).

    Returns
    t    : 1D array of times for the whole mission
    z    : 4xN array of states [x, y, vx, vy] for the whole mission
    ends : dict of phase name -> index in t/z where that phase ends
    """
    # Run 1: entry until just after aerocapture periapsis
    t1, z1 = solve_ivp(state_deriv_titan, 0, 40000, dt,
                       initial_state(beta), stop=passed_periapsis)

    # Run 2: climb out until apoapsis
    t2, z2 = solve_ivp(state_deriv_titan, t1[-1], t1[-1] + 40000, dt,
                       z1[:, -1:], stop=passed_apoapsis)
    z_apo = z2[:, -1]

    # Burn 1: raise periapsis out of the atmosphere
    dv1 = dv_raise_periapsis(z_apo, r_park)
    z_b1 = apply_burn(z_apo, dv1)

    # Run 3: coast down to the new periapsis
    t3, z3 = solve_ivp(state_deriv_titan, t2[-1], t2[-1] + 40000, dt,
                       z_b1[:, np.newaxis], stop=passed_periapsis)
    z_peri = z3[:, -1]

    # Burn 2: circularise
    dv2 = dv_circularise(z_peri)
    z_circ = apply_burn(z_peri, dv2)
    r_c = np.hypot(z_circ[0], z_circ[1])

    # Where on the circular orbit to do the deorbit burn
    theta_burn = find_theta_burn(target_angle, dv3, r_c, t3[-1], dt)

    # Run 4: coast on the circular orbit until reaching theta_burn
    # (orbit is anticlockwise, so stop once the angle has just passed theta_burn)
    T = 2*np.pi*np.sqrt(r_c**3 / GM)
    t4, z4 = solve_ivp(state_deriv_titan, t3[-1], t3[-1] + 1.1*T, dt,
                   z_circ[:, np.newaxis],
                   stop=lambda t, z: 0 <= wrap_angle(np.arctan2(z[1], z[0]) - theta_burn) < 0.01)

    # Burn 3 + Run 5: deorbit and descend until hitting the surface
    z_b3 = apply_burn(z4[:, -1], dv3)
    t5, z5 = solve_ivp(state_deriv_titan, t4[-1], t4[-1] + 40000, dt,
                       z_b3[:, np.newaxis], stop=hit_titan)

    # Stitch the runs together (drop the first point of each later run,
    # it duplicates the last point of the previous run)
    runs = [(t1, z1), (t2, z2), (t3, z3), (t4, z4), (t5, z5)]
    names = ['aerocapture', 'climb', 'transfer', 'parking', 'descent']
    t_all = [t1]
    z_all = [z1]
    for tk, zk in runs[1:]:
        t_all.append(tk[1:])
        z_all.append(zk[:, 1:])
    t = np.concatenate(t_all)
    z = np.concatenate(z_all, axis=1)

    ends = {}
    n = -1
    for name, piece in zip(names, t_all):
        n += len(piece)
        ends[name] = n

    print(f'dv1 = {dv1:.1f} m/s, dv2 = {dv2:.1f} m/s, dv3 = {dv3:.1f} m/s')
    print(f'theta_burn = {np.degrees(theta_burn):.2f} deg, target = {np.degrees(target_angle):.2f} deg, '
          f'landed at {np.degrees(np.arctan2(z[1, -1], z[0, -1])):.2f} deg')

    # burns: (index in t/z where the burn happens, dv in m/s along velocity)
    # dv > 0 = prograde (speed up), dv < 0 = retrograde (slow down)
    burns = [(ends['climb'], dv1), (ends['transfer'], dv2), (ends['parking'], dv3)]

    return t, z, ends, burns


if __name__ == '__main__':
    beta = np.radians(4.883374480677808)   # from find_beta
    r_park = R + 1000e3                    # 1000 km parking orbit
    dt = 1

    target_angle = np.radians(120)    # stand-in for a click

    # Run 1: entry until just after aerocapture periapsis
    t1, z1 = solve_ivp(state_deriv_titan, 0, 40000, dt,
                       initial_state(beta), stop=passed_periapsis)

    # Run 2: climb out until apoapsis
    t2, z2 = solve_ivp(state_deriv_titan, t1[-1], t1[-1] + 40000, dt,
                       z1[:, -1:], stop=passed_apoapsis)
    z_apo = z2[:, -1]

    # Burn 1: raise periapsis out of the atmosphere
    dv1 = dv_raise_periapsis(z_apo, r_park)
    z_b1 = apply_burn(z_apo, dv1)

    # Run 3: coast down to the new periapsis
    t3, z3 = solve_ivp(state_deriv_titan, t2[-1], t2[-1] + 40000, dt,
                       z_b1[:, np.newaxis], stop=passed_periapsis)
    z_peri = z3[:, -1]

    # Burn 2: circularise
    dv2 = dv_circularise(z_peri)
    z_circ = apply_burn(z_peri, dv2)

    # Run 4: one full circular orbit (no stop)
    r_c = np.hypot(z_circ[0], z_circ[1])
    T = 2*np.pi*np.sqrt(r_c**3 / GM)
    t4, z4 = solve_ivp(state_deriv_titan, t3[-1], t3[-1] + T, dt, z_circ[:, np.newaxis])
    
    # Testing functions
    dv3 = -200
    for th in [0, 30, 60, 90]:
            phi = landing_angle(np.radians(th), dv3, r_c, t4[-1])
            print(th, '->', np.degrees(phi))
    
    phi_target = np.radians(-45)
    theta_burn = find_theta_burn(phi_target, dv3, r_c, t4[-1])
    print('theta_burn =', np.degrees(theta_burn))                                   # expect ~33.8
    print('lands at   =', np.degrees(landing_angle(theta_burn, dv3, r_c, t4[-1])))  # expect 120

    #Run 5: deorbit and descent
    phi, z5 = landing_angle(theta_burn, dv3, r_c, t4[-1], return_traj=True)
    phi_target = np.radians(-179)
    theta_burn = find_theta_burn(phi_target, dv3, r_c, t4[-1])
    print('theta_burn =', np.degrees(theta_burn))                                   # expect ~33.8
    print('lands at   =', np.degrees(landing_angle(theta_burn, dv3, r_c, t4[-1])))  # expect 120


    # Checks
    alt4 = np.hypot(z4[0], z4[1]) - R
    print('aerocapture peri alt =', (np.hypot(z1[0,-1], z1[1,-1]) - R)/1e3, 'km')
    print('apo alt  =', (np.hypot(z_apo[0], z_apo[1]) - R)/1e3, 'km')
    print('dv1      =', dv1, 'm/s')
    print('peri alt =', (np.hypot(z_peri[0], z_peri[1]) - R)/1e3, 'km')
    print('dv2      =', dv2, 'm/s')
    print('circular orbit alt range:', alt4.min()/1e3, 'to', alt4.max()/1e3, 'km')
    print('orbit period T =', T, 's')

    # Plot
    plt.figure()
    theta = np.linspace(0, 2*np.pi, 500)
    plt.fill(R*np.cos(theta)/1e3, R*np.sin(theta)/1e3, color='orange', label='Titan')
    plt.plot(z1[0]/1e3, z1[1]/1e3, label='Aerocapture pass')
    plt.plot(z2[0]/1e3, z2[1]/1e3, label='Climb to apoapsis')
    plt.plot(z3[0]/1e3, z3[1]/1e3, label='Transfer (after burn 1)')
    plt.plot(z4[0]/1e3, z4[1]/1e3, label='1000 km circular orbit')
    plt.plot(z5[0]/1e3, z5[1]/1e3, label='Descent and Landing')
    plt.axis('equal'); plt.xlabel('x, km'); plt.ylabel('y, km'); plt.legend()
    plt.show()
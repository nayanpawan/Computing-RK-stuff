import tkinter as tk
import random
import numpy as np
from descent import R, apoapsis_altitude          # use the same R as the physics
from landing import full_mission

W, H = 1600, 1000
cx = W * 0.3
cy = H * 0.2

scale = 460 / 12.2e6     # whole mission
R_px = R * scale         # Titan radius in pixels


def to_pixels(x, y):                     # CHANGED: one place for scale, offset and y-flip
    return cx + x*scale, cy - y*scale

#intialising tkinter window#
root = tk.Tk()
root.title('Titan Lander')
root.config(bg='black')

canvas = tk.Canvas(root, width=W, height=H, bg='black')
canvas.pack()

# random star pattern#
for i in range(500):
    x = random.randint(0, W)
    y = random.randint(0, H)
    size = random.choice([1, 1,1,1,1,1,1,1,1,1, 2,2, 3])      # mostly tiny, a few bigger
    canvas.create_oval(x, y, x+size, y+size, fill='white', outline='')

# Titan#
canvas.create_oval(cx - R_px, cy - R_px, cx + R_px, cy + R_px, fill='orange', outline='')

# speed / altitude readout#
info = canvas.create_text(20, 20, anchor='nw', fill='white', font=('Consolas', 14), text='')


# satellite#
# trapezoid corners relative to the satellite centre
shape = [(-4, -6), (4, -6), (8, 6), (-8, 6)]

def rotate_to_titan(px, py, local_pts):
    # Turns points given relative to the satellite#
    # into canvas pixels, so the shape's 'down' always points at Titan's centre#
    dx = cx - px
    dy = cy - py
    d = np.hypot(dx, dy)
    ux, uy = dx/d, dy/d        # unit vector from satellite towards Titan (local y)
    tx, ty = uy, -ux  
    pts = []
    for sx, sy in local_pts:
        pts += [px + sx*tx + sy*ux, py + sx*ty + sy*uy]
    return pts

def sat_points(px, py):
    # wide face (y = +6) faces Titan, so it stays parallel to the surface tangent
    return rotate_to_titan(px, py, shape)

x_sat, y_sat = to_pixels(12e6, 2e6)      
sat = canvas.create_polygon(sat_points(x_sat, y_sat), fill='white', outline='grey')

# parachute: red canopy + two white strings, hidden until deployed
chute = canvas.create_polygon(0, 0, 0, 0, fill='red', outline='', state='hidden')
string_l = canvas.create_line(0, 0, 0, 0, fill='white', state='hidden')
string_r = canvas.create_line(0, 0, 0, 0, fill='white', state='hidden')

def chute_points(px, py):
    return rotate_to_titan(px, py, [(-10, -30), (10, -30), (16, -20), (-16, -20)])

# engine fireball: orange outer flame + yellow core, hidden except during a burn
fire_outer = canvas.create_oval(0, 0, 0, 0, fill='orange red', outline='', state='hidden')
fire_inner = canvas.create_oval(0, 0, 0, 0, fill='yellow', outline='', state='hidden')
fire_frames = 15       # how many animation frames each fireball stays visible
fire_left = 0          # frames left on the current fireball
fire_dv = 0            # dv of the current burn (its sign sets the exhaust side)

def draw_fireball(px, py, i, dv):
    # Thrust is along +v for dv > 0 and along -v for dv < 0.
    # Exhaust leaves opposite to the thrust, so the flame sits on that side.
    vx, vy = z[2, i], -z[3, i]           # velocity in screen coords (y flipped)
    v = np.hypot(vx, vy)
    ex, ey = -np.sign(dv) * vx/v, -np.sign(dv) * vy/v   # unit vector of exhaust direction

    fx, fy = px + 14*ex, py + 14*ey      # flame centre, just behind the engine
    canvas.coords(fire_outer, fx - 7, fy - 7, fx + 7, fy + 7)
    canvas.coords(fire_inner, fx - 3.5, fy - 3.5, fx + 3.5, fy + 3.5)
    canvas.itemconfig(fire_outer, state='normal')
    canvas.itemconfig(fire_inner, state='normal')
    canvas.tag_raise(fire_outer)
    canvas.tag_raise(fire_inner)


target = None      # will hold the surface point once selected#
selected = False   # becomes True once the user has picked a point#
ring = 20

steps_per_frame = 100      # simulation steps advanced each frame#
frame_ms = 10              # delay between frames, ms#


def on_click(event):
    global target, selected

#takes x and y of click point#
    dx = event.x - cx
    dy = event.y - cy
    dist = np.sqrt(dx**2 + dy**2)
    if abs(dist - R_px) > ring:
        return                   # outside the clickable ring: ignore

    # closest point on Titan's surface (pixels)
    sx = cx + R_px * dx/dist
    sy = cy + R_px * dy/dist

    # same point in metres, physics coordinates
    x = (sx - cx) / scale
    y = -(sy - cy) / scale
    target = (x, y)

    canvas.create_oval(sx-4, sy-4, sx+4, sy+4, fill='red', outline='')
    canvas.unbind('<Button>')       # ignore any further clicks

    selected = True
    run_simulation()

canvas.bind('<Button>', on_click)

apoapsis=apoapsis_altitude(np.radians(4.8834))/1000

def run_simulation():
    global t, z, ends,burns
    if not selected:
        return

    canvas.itemconfig(info, text='Simulating...')
    root.update_idletasks()

    theta_target = np.arctan2(target[1], target[0])
    t, z, ends, burns = full_mission(theta_target)

    animate(0, x_sat, y_sat)


phase_names = {'aerocapture': 'Aerocapture', 'climb': 'Climb to apoapsis',
               'transfer': 'Transfer orbit', 'parking': 'Parking orbit',
               'descent': 'Descent and landing'}

def current_phase(i):
    for name, end in ends.items():      # ends is ordered by mission phase
        if i <= end:
            return phase_names[name]
    return phase_names['descent']


def animate(i, prev_px, prev_py, prev_i=-1):
    #animation of movement, trail and burns#
    global fire_left, fire_dv
    i = min(i, len(t) - 1)
    px, py = to_pixels(z[0, i], z[1, i])

    # start a fireball if a burn happened between the last frame and this one
    for burn_i, dv in burns:
        if prev_i < burn_i <= i:
            fire_left = fire_frames
            fire_dv = dv

    if fire_left > 0:
        draw_fireball(px, py, i, fire_dv)
        fire_left -= 1

    # trail
    canvas.create_line(prev_px, prev_py, px, py, fill='cyan')

    # move satellite
    canvas.coords(sat, *sat_points(px, py))
    canvas.tag_raise(sat)          # keep it drawn above the trail

    # readout
    v = np.sqrt(z[2, i]**2 + z[3, i]**2)
    h = np.sqrt(z[0, i]**2 + z[1, i]**2) - R
    v_impact=0
    if h<=0:
        v_impact=v
        v=0
    canvas.itemconfig(info, text=f'Phase: {current_phase(i)}\nt = {t[i]:1.0f} s\nSpeed = {v:1.0f} m/s\nAltitude = {max(h, 0)/1e3:1.0f} km' + (f'\nIMPACT SPEED =  {v_impact:1.0f} m/s')+ (f'\nApoapsis =  {apoapsis:1.0f} Km'))

#deploy chute when close to atmosphere#
    if h < 450e3 and v < 400:
        canvas.itemconfig(chute, state='normal')
        canvas.itemconfig(string_l, state='normal')
        canvas.itemconfig(string_r, state='normal')

        canvas.coords(chute, *chute_points(px, py))
        canvas.coords(string_l, *rotate_to_titan(px, py, [(-16, -20), (-6, -6)]))   # canopy corner to satellite
        canvas.coords(string_r, *rotate_to_titan(px, py, [(16, -20), (6, -6)]))

        canvas.tag_raise(chute)
        canvas.tag_raise(string_l)
        canvas.tag_raise(string_r)


    if i < len(t) - 1:
        root.after(frame_ms, animate, i + steps_per_frame, px, py, i)


root.mainloop()
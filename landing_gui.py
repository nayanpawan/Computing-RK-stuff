import tkinter as tk
import random
import numpy as np
from descent import R, apoapsis_altitude          # use the same R as the physics
from landing import full_mission

# Tkinter GUI: click a point on Titan's surface and the lander flies the full
# mission (aerocapture, parking orbit, deorbit) and lands there.
# The last 3 runs stay on screen in different colours.

W, H = 1600, 1000       # window size, pixels
cx = W * 0.3            # Titan's centre on screen, pixels
cy = H * 0.2

scale = 460 / 12.2e6     # pixels per metre, chosen so the whole mission fits on screen
R_px = R * scale         # Titan radius in pixels


# converts physics coordinates (m) to screen pixels
# (screen y points down, so y is flipped)
def to_pixels(x, y):
    return cx + x*scale, cy - y*scale

# setting up the tkinter window
root = tk.Tk()
root.title('Titan Lander')
root.config(bg='black')

canvas = tk.Canvas(root, width=W, height=H, bg='black')
canvas.pack()

# random star pattern for the background
for i in range(500):
    x = random.randint(0, W)
    y = random.randint(0, H)
    size = random.choice([1, 1,1,1,1,1,1,1,1,1, 2,2, 3])      # mostly tiny, a few bigger
    canvas.create_oval(x, y, x+size, y+size, fill='white', outline='')

# Titan
canvas.create_oval(cx - R_px, cy - R_px, cx + R_px, cy + R_px, fill='orange', outline='')

# speed / altitude readout in the top left
info = canvas.create_text(20, 20, anchor='nw', fill='white', font=('Consolas', 14), text='')


# satellite
# trapezoid corners relative to the satellite centre, in pixels
shape = [(-4, -6), (4, -6), (8, 6), (-8, 6)]

def rotate_to_titan(px, py, local_pts):
    # takes points given relative to the satellite and turns them into
    # canvas pixels, rotated so the shape's 'down' always points at Titan's centre
    dx = cx - px
    dy = cy - py
    d = np.hypot(dx, dy)
    ux, uy = dx/d, dy/d        # unit vector from satellite towards Titan (local y)
    tx, ty = uy, -ux           # perpendicular to that, i.e. along the surface (local x)
    pts = []
    for sx, sy in local_pts:
        pts += [px + sx*tx + sy*ux, py + sx*ty + sy*uy]
    return pts

def sat_points(px, py):
    # the wide side of the trapezoid (y = +6) faces Titan
    return rotate_to_titan(px, py, shape)

# start the satellite at the mission start point (12000 km, 2000 km)
x_sat, y_sat = to_pixels(12e6, 2e6)
sat = canvas.create_polygon(sat_points(x_sat, y_sat), fill='white', outline='grey')

# parachute: red canopy + two white strings, hidden until deployed
chute = canvas.create_polygon(0, 0, 0, 0, fill='red', outline='', state='hidden')
string_l = canvas.create_line(0, 0, 0, 0, fill='white', state='hidden')
string_r = canvas.create_line(0, 0, 0, 0, fill='white', state='hidden')

# canopy shape, drawn above the satellite (on the side away from Titan)
def chute_points(px, py):
    return rotate_to_titan(px, py, [(-10, -30), (10, -30), (16, -20), (-16, -20)])

# engine fireball: orange outer flame + yellow core, hidden except during a burn
fire_outer = canvas.create_oval(0, 0, 0, 0, fill='orange red', outline='', state='hidden')
fire_inner = canvas.create_oval(0, 0, 0, 0, fill='yellow', outline='', state='hidden')
fire_frames = 15       # how many animation frames each fireball stays visible
fire_left = 0          # frames left on the current fireball
fire_dv = 0            # dv of the current burn (its sign sets the exhaust side)
fire_i=0               # index in the trajectory where the current burn happened

def draw_fireball(px, py, i, dv):
    # thrust is along +v for dv > 0 and along -v for dv < 0
    # exhaust leaves opposite to the thrust, so the flame goes on that side
    # (z here is the global trajectory set in run_simulation)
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


target = None      # will hold the surface point once selected
selected = False   # becomes True once the user has picked a point
ring = 20          # how close to the surface a click has to be, pixels

steps_per_frame = 100      # simulation steps advanced each frame (100 s with dt = 1)
frame_ms = 10              # delay between frames, ms

run_count=0                         # number of runs so far
colours=['magenta','blue','green']  # each run gets one of these
run_tags=[]                         # canvas tags of the runs on screen, so old ones can be deleted

run_info = []        # details of the runs on screen, oldest first

# draws the panel listing burn and landing positions for each run on screen
def draw_panel():
    canvas.delete('panel')                       # clear old rows, then redraw from run_info
    px0, py0 = 20, 230                        # top-left of the panel
    for k, r in enumerate(run_info):
        y = py0 + k*60
        canvas.create_rectangle(px0, y, px0 + 12, y + 40,
                                fill=r['colour'], outline='', tags='panel')
        canvas.create_text(px0 + 22, y, anchor='nw', fill='white',
                           font=('Consolas', 12), tags='panel',
                           text=f"Burn: ({r['burn_x']:8.1f}, {r['burn_y']:8.1f}) km\n"
                                f"Land: ({r['land_x']:8.1f}, {r['land_y']:8.1f}) km")

# handles a mouse click: picks the landing point and starts a new run
def on_click(event):
    global target, selected, run_count, fire_left

    # x and y of the click relative to Titan's centre
    dx = event.x - cx
    dy = event.y - cy
    dist = np.sqrt(dx**2 + dy**2)
    if abs(dist - R_px) > ring:
        return                   # outside the clickable ring: ignore

    # new run: keep at most 3 on screen
    run_count += 1
    run_tags.append(f'run{run_count}')
    if len(run_tags) > 3:
        canvas.delete(run_tags.pop(0))      # remove oldest run's trail, target and burn marker

    # hide parachute and fireball left over from the previous landing
    fire_left = 0
    for item in (chute, string_l, string_r, fire_outer, fire_inner):
        canvas.itemconfig(item, state='hidden')

    # closest point on Titan's surface to the click (pixels)
    sx = cx + R_px * dx/dist
    sy = cy + R_px * dy/dist

    # same point in metres, physics coordinates
    x = (sx - cx) / scale
    y = -(sy - cy) / scale
    target = (x, y)

    # target dot in this run's colour, tagged so it is removed with the run
    canvas.create_oval(sx-4, sy-4, sx+4, sy+4, fill=colours[run_count % 3], outline='', tags=f'run{run_count}')
    canvas.unbind('<Button>')       # ignore clicks until this run finishes

    selected = True

    # remove the oldest row from the panel so it matches the paths on screen
    if len(run_info) == 3:
        run_info.pop(0)                          # oldest row goes with its path
        draw_panel()

    run_simulation()

canvas.bind('<Button>', on_click)

# apoapsis for the readout - runs the aerocapture once at startup (same beta as full_mission)
apoapsis=apoapsis_altitude(np.radians(4.883188968659777))/1000

# runs the physics for the chosen target, then starts the animation
def run_simulation():
    global t, z, ends, burns
    if not selected:
        return

    canvas.itemconfig(info, text='Simulating...')
    root.update_idletasks()     # update the screen now so 'Simulating...' shows while it runs

    # target as an angle from the +x axis
    theta_target = np.arctan2(target[1], target[0])
    t, z, ends, burns = full_mission(theta_target)

    # deorbit burn marker (burn 3 = last in burns), kept with this run
    i_b3 = burns[-1][0]
    run_info.append({'colour': colours[run_count % 3],
                     'burn_x': z[0, i_b3] / 1e3,
                     'burn_y': z[1, i_b3] / 1e3,
                     'land_x': z[0, -1] / 1e3,
                     'land_y': z[1, -1] / 1e3})
    bx, by = to_pixels(z[0, i_b3], z[1, i_b3])
    canvas.create_rectangle(bx-4, by-4, bx+4, by+4,
                            fill=colours[run_count % 3], outline='',
                            tags=f'run{run_count}')

    # NOTE: this runs the same mission a second time and gives the same result,
    # and xb, yb, xl, yl below aren't used - left over from an earlier version
    t, z, ends, burns = full_mission(theta_target)

    i_b3 = burns[-1][0]                          # deorbit burn index
    xb, yb = z[0, i_b3], z[1, i_b3]
    xl, yl = z[0, -1], z[1, -1]                  # landing point = last point

    # start the animation from the first point
    animate(0, x_sat, y_sat)


# names shown in the readout for each phase
phase_names = {'aerocapture': 'Aerocapture', 'climb': 'Climb to apoapsis',
               'transfer': 'Transfer orbit', 'parking': 'Parking orbit',
               'descent': 'Descent and landing'}

# works out which phase trajectory point i is in
def current_phase(i):
    for name, end in ends.items():      # ends is ordered by mission phase
        if i <= end:
            return phase_names[name]
    return phase_names['descent']


def animate(i, prev_px, prev_py, prev_i=-1):
    # draws one frame: moves the satellite to point i, extends the trail,
    # shows any burns and updates the readout, then schedules the next frame
    global fire_left, fire_dv, fire_i
    i = min(i, len(t) - 1)      # don't go past the end of the trajectory
    px, py = to_pixels(z[0, i], z[1, i])

    # start a fireball if a burn happened between the last frame and this one
    for burn_i, dv in burns:
        if prev_i < burn_i <= i:                        # any burn: start flame
            fire_left = fire_frames
            fire_dv = dv
            fire_i = burn_i

            # deorbit burn only: add square marker
            # (note: run_simulation already draws one in the same place)
            if burn_i == burns[-1][0]:
                bx, by = to_pixels(z[0, burn_i], z[1, burn_i])
                canvas.create_rectangle(bx-4, by-4, bx+4, by+4,
                                        fill=colours[run_count % 3], outline='',
                                        tags=f'run{run_count}')

    # keep the fireball at the point where the burn happened for fire_frames frames
    if fire_left > 0:
        bx, by = to_pixels(z[0, fire_i], z[1, fire_i])           # stored burn point, not px, py
        draw_fireball(bx, by, fire_i, fire_dv)
        fire_left -= 1
        if fire_left == 0:
            canvas.itemconfig(fire_outer, state='hidden')
            canvas.itemconfig(fire_inner, state='hidden')

    # trail from the last frame's position to this one
    canvas.create_line(prev_px, prev_py, px, py,fill=colours[run_count % 3], tags=f'run{run_count}')

    # move satellite
    canvas.coords(sat, *sat_points(px, py))
    canvas.tag_raise(sat)          # keep it drawn above the trail

    # readout: speed and altitude at this point
    v = np.sqrt(z[2, i]**2 + z[3, i]**2)
    h = np.sqrt(z[0, i]**2 + z[1, i]**2) - R
    # once it hits the ground, store the speed as the impact speed and show speed as 0
    v_impact=0
    if h<=0:
        v_impact=v
        v=0
    canvas.itemconfig(info, text=f'Phase: {current_phase(i)}\nt = {t[i]:1.0f} s\nSpeed = {v:1.0f} m/s\nAltitude = {max(h, 0)/1e3:1.0f} km' + (f'\nIMPACT SPEED =  {v_impact:1.0f} m/s')+ (f'\nApoapsis =  {apoapsis:1.0f} Km'))

    # parachute is only for show - the physics has no parachute drag
    # it appears once the craft is low (below 450 km) and has slowed below 400 m/s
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


    # if not landed yet, draw the next frame steps_per_frame points further on
    if i < len(t) - 1:
        root.after(frame_ms, animate, i + steps_per_frame, px, py, i)
    else:
        canvas.bind('<Button>', on_click)        # allow clicks again
        draw_panel()                             # landing done: add this run's row


root.mainloop()

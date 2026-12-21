import numpy as np
import math

SPEED_OF_LIGHT  = 299792458.0
A_ref = 42164200
mu = 3.986005e14
Omega_dot_e = 7.2921151467e-5
ELEVATION_ANGLE_THRESHOLD = 0.26179938779914941


WGS84_A = 6378137.0  # Earth's semi-major axis (meters)
FE_WGS84 = 1 / 298.257223563  # Earth's flattening
E2 = FE_WGS84 * (2 - FE_WGS84) 



def ecef_to_latlong(r):
    r2 = r[0]**2 + r[1]**2  
    v = WGS84_A
    z=r[2]
    zk = 0.0

    while abs(z - zk) >= 1e-4:  
        zk = z
        sinp = z / np.sqrt(r2 + z**2)
        v = WGS84_A / np.sqrt(1 - E2 * sinp**2)
        z = r[2] + v * E2 * sinp

    pos = np.zeros(3)
    pos[0] = np.arctan(z / np.sqrt(r2)) if r2 > 1e-12 else (np.pi / 2 if r[2] > 0 else -np.pi / 2)
    pos[1] = np.arctan2(r[1], r[0]) if r2 > 1e-12 else 0.0
    pos[2] = np.sqrt(r2 + z**2) - v

    return pos


def ecef_to_enu(pos, r):
    sinp, cosp = np.sin(pos[0]), np.cos(pos[0])
    sinx, cosx = np.sin(pos[1]), np.cos(pos[1])

    e = np.array([
        -sinx * r[0] + cosx * r[1],
        -sinp * cosx * r[0] - sinp * sinx * r[1] + cosp * r[2],
        cosp * cosx * r[0] + cosp * sinx * r[1] + sinp * r[2]
    ])
    return e



def sat_az_el(pos, e):
    az, el = 0.0, np.pi / 2
    if pos[2] > -6378137.0:  # WGS84_A
        enu = ecef_to_enu(pos, e)
        enu_norm2 = enu[0]**2 + enu[1]**2

        az = np.arctan2(enu[0], enu[1]) if enu_norm2 >= 1e-12 else 0.0
        if az < 0:
            az += 2 * np.pi
        el = np.arcsin(enu[2])

    return np.array([az, el])


    
def compute_receiver_position(nav_data,no_of_channels):

    rx_ecef = np.zeros(3)
    unit_vector_bw_tx_rx = np.zeros(3)
    azel = np.zeros(3)
    time = 0
    
    
    
    max_iters = 100
    
    sv_ecef_x = np.zeros(no_of_channels)
    sv_ecef_y = np.zeros(no_of_channels)
    sv_ecef_z = np.zeros(no_of_channels)
    sv_time = np.zeros(no_of_channels)
    dpr = np.zeros(no_of_channels)
    H_matrix = np.zeros((no_of_channels, 4))    

    for i in range(no_of_channels):
        sv_ecef_x[i] = nav_data[i].ecef_x
        sv_ecef_y[i] = nav_data[i].ecef_y
        sv_ecef_z[i] = nav_data[i].ecef_z
        sv_time[i]   = nav_data[i].tr_time_corr
    
    for j in range(max_iters):
        # print(j)
        lat_long = ecef_to_latlong(rx_ecef)
        valid_sv = 0
        excluded_sv = -1*np.ones(no_of_channels)
        for ch in range(no_of_channels):
            
            geometric_range = np.sqrt((rx_ecef[0] - sv_ecef_x[ch])**2 +  
                                      (rx_ecef[1] - sv_ecef_y[ch])**2 + 
                                      (rx_ecef[2] - sv_ecef_z[ch])**2 )  
            
            geometric_range += Omega_dot_e * (rx_ecef[1] * sv_ecef_x[ch]  - sv_ecef_y[ch] * rx_ecef[0])/SPEED_OF_LIGHT
            
            
            unit_vector_bw_tx_rx[0] = (sv_ecef_x[ch] - rx_ecef[0])/geometric_range
            unit_vector_bw_tx_rx[1] = (sv_ecef_y[ch] - rx_ecef[1])/geometric_range     
            unit_vector_bw_tx_rx[2] = (sv_ecef_z[ch] - rx_ecef[2])/geometric_range
            
            azel = sat_az_el(lat_long, unit_vector_bw_tx_rx)
            #Filtering the satellites based on the elevation angle 
            if (azel[1] < ELEVATION_ANGLE_THRESHOLD):
            
                excluded_sv[ch] = ch
                #print(f" ***************** for sat = {nav_data[ch].prnid}  elevation_angle = {azel[1]} ****************\n")
                continue
            
            
            #print(f"j = {j}, ch = {ch} ,azel = {azel}")

            
            
            receive_time_uncorr = nav_data[ch].receive_time_uncorr
            
            #compute ionospheric and troposhperic corrections later
            
            #Form Hmatrix
            if ( ch != excluded_sv[ch]) :
                dpr[ch]     =  (nav_data[ch].pseudorange - SPEED_OF_LIGHT * nav_data[ch].Tgd) - (geometric_range + time - SPEED_OF_LIGHT * nav_data[ch].delta_t_sv) 
                H_matrix[ch][0] = -unit_vector_bw_tx_rx[0]
                H_matrix[ch][1] = -unit_vector_bw_tx_rx[1]
                H_matrix[ch][2] = -unit_vector_bw_tx_rx[2]
                H_matrix[ch][3] = 1
                valid_sv += 1
        
        if (valid_sv < 4):
            continue
        
        #compute H.T@H
        A = np.transpose(H_matrix) @ H_matrix
        b = np.transpose(H_matrix)@dpr
        x = np.linalg.solve(A,b)
        
        dx = x[0]
        dy = x[1]
        dz = x[2]
        dt = x[3]
        
        error = np.linalg.norm(x)
        
        if(error < 1e-8):
            break
        
        rx_ecef[0] += dx
        rx_ecef[1] += dy
        rx_ecef[2] += dz
        
        time += dt
    
    return rx_ecef
  
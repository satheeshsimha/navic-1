import numpy as np

def read_from_file(file,samples_in_10ms,bytes_per_sample):
    
    data = file.read(samples_in_10ms*bytes_per_sample)
    # Convert the binary data to integers (int16 for I and Q)
    if (bytes_per_sample == 2 or bytes_per_sample == 1):
        samples = np.frombuffer(data, dtype=np.int8)
    elif bytes_per_sample == 4:
        samples = np.frombuffer(data, dtype=np.int16)
    
    if (bytes_per_sample == 1):
        msb_nibble = (samples >> 4) & 0x0F
        lsb_nibble = samples & 0x0F
 
        # 4-bit two's complement: values 0..7 stay as-is, 8..15 mean -8..-1
        Q_samples = np.where(msb_nibble >= 8, msb_nibble.astype(np.int8) - 16, msb_nibble).astype(np.int8)
        I_samples = np.where(lsb_nibble >= 8, lsb_nibble.astype(np.int8) - 16, lsb_nibble).astype(np.int8)
    else :
        # Separate I and Q (assumes interleaved I/Q format)
        I_samples = samples[0::2]  # Take every even index for I
        Q_samples = samples[1::2]  # Take every odd index for Q

    # Combine I and Q as complex samples (if needed)
    complex_samples = I_samples + 1j * Q_samples
    
    return complex_samples

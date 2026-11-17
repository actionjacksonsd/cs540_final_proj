'''
transfer the instructions to integer
or transfer the integer to instructions
input: int list
output: one integer
'''


def insn2int_inverse(insn_list):
    '''
    transfer the instruction to integer with inverse order (little-endian)
    example:
    [72, 137, 229] ==> 15042888 (72 + 137*256 + 229*256*256)
    :param insn_list: list of ints (bytes)
    :return insn_int: integer representation
    '''
    # Using built-in bytes conversion for performance and clarity
    return int.from_bytes(bytes(insn_list), byteorder='little')


def insn2int(insn_list):
    '''
    transfer the instruction to integer (big-endian)
    example:
    [72, 137, 229] ==> 4753893 (72*256*256 + 137*256 + 229)
    :param insn_list: list of ints (bytes)
    :return insn_int: integer representation
    '''
    return int.from_bytes(bytes(insn_list), byteorder='big')

from setuptools import find_packages, setup

package_name = 'drone_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='mohiyuddin',
    maintainer_email='mohammadmohiyuddin1234@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'frontier=drone_control.frontier:main',
            'control=drone_control.control:main',
            'control1=drone_control.control1:main',
            'control_original=drone_control.control_original:main',
            'px4_control=drone_control.px4_setpoints:main',
            'ardu_odom=drone_control.ardu_odom:main',
            'ardu_control=drone_control.ardupiolet_setpoints:main',
        ],
    },
)

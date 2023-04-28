This page gives an overview of how to use 


_Note_: A full example that contains everything discussed in this page can be found 'INSERT LINK HERE'.

## Creating timer

```c++
xpu::settings settings;
settings.profile = true;
xpu::initialize(settings);

// ...

xpu::timings timings;
{
  xpu::scoped_timer t_{"Name", &timings};

  xpu::queue queue;
  queue.copy(buf_a, xpu::h2d);
  queue.copy(buf_b, xpu::h2d);
  queue.memset(buf_tmp, 0);
  queue.launch<KernelA>(...);
  queue.launch<KernelB>(...);
  queue.launch<KernelA>(...);
  queue.copy(buf_c, xpu::d2h);
  queue.wait();
}
```

After the timer `t_` goes out of scope, the measured times can be accessed in `timings`. E.g. printing the elapsed time on the console could look something like this:
```c++
// Total elapsed (wall) time
cout << "Elapsed time: " << timings.wall() << " ms" << endl;

// Time spent in memory operations
cout << "memcpy (host -> device): " << timings.copy(xpu::h2d) << " ms" << endl;
cout << "memcpy (device -> host): " << timings.copy(xpu::d2h) << " ms" << endl;
cout << "memset:                  " << timings.memset()       << " ms" << endl;

// Time spent on kernel executions

// Access times for a specific kernel
xpu::kernel_timings kernel_a_t = timings.kernel<KernelA>(); 
cout << cout << "Kernel " << kernel_a_t.name() << " took " << kernel_a_t.total() << " ms." << endl

// For more details, also the times for each invocation is stored
std::vector<double> invocations = kernel_a_t.times();
cout << "Call 0 took " << invocations[0] << " ms." << endl;
cout << "Call 1 took " << invocations[1] << " ms." << endl;

// OR get times for all kernels executed while the timer was active
std::vector<xpu::kernel_timings> kernel_times = timings.kernels();

// Print times for all kernels
for (xpu::kernel_timings &kt : kernel_times) 
  cout << "Kernel " << kt.name() << " took " << kt.total() << " ms." << endl
```

_Note_: In some situations using the RAII-based `scoped_timers` might be inconvenient. In that case use `xpu::push_timer("Name")` and `xpu::pop_timer()` instead to push a new timer on the stack and destroy it again. `pop_timer` will return the collected `xpu::timings` in that case.

## Nesting timers

## Measuring throughput 
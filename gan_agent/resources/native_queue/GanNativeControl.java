package gan.runtime;

public final class GanNativeControl {
    private static volatile boolean stopped;
    private static volatile long deadline;
    private static volatile boolean optimizing;

    public static void begin() {
        double seconds = Double.parseDouble(System.getProperty("gan.native.seconds"));
        if (!Double.isFinite(seconds) || seconds <= 0) throw new IllegalArgumentException("Invalid stage budget");
        stopped = false;
        optimizing = true;
        deadline = Long.parseLong(System.getProperty("gan.native.deadline_ns"));
        System.setProperty("gan.native.started_ms", Long.toString(System.currentTimeMillis()));
        System.setProperty("gan.native.stop_ms", "0");
        System.setProperty("gan.native.stop_reason", "running");
        System.setProperty("gan.native.dispatch_stop_ms", "0");
        System.setProperty("gan.native.batch_stop_ms", "0");
        // 同一进程可执行多个阶段，不能让失败或未调用的观测继承上一阶段数值。
        for (String key : System.getProperties().stringPropertyNames()) {
            if (key.startsWith("gan.native.numerics.")) System.clearProperty(key);
        }
        System.setProperty("gan.native.numerics.optimizer_epsilon_status", "not_observed");
    }

    public static synchronized void observeNumerics(Object callback, double[] coordinates, double[] gradient) {
        if (!System.getProperty("gan.native.numerics.optimizer_epsilon_status", "not_observed").equals("not_observed")) return;
        // 只读真实回调的epsilon及映射；不改变候选、梯度、边界或原生算法选项。
        try {
            java.lang.reflect.Field epsilonField = callback.getClass().getDeclaredField("val$eps");
            java.lang.reflect.Field boundsField = callback.getClass().getDeclaredField("val$popBoundary");
            epsilonField.setAccessible(true);
            boundsField.setAccessible(true);
            double epsilon = epsilonField.getDouble(callback);
            double[][] bounds = (double[][]) boundsField.get(callback);
            Class<?> utility = Class.forName("com.platformda.optimize.OptUtil", true, callback.getClass().getClassLoader());
            java.lang.reflect.Method decode = utility.getMethod("getValuesInAppSpace", double[].class, double[][].class);
            double[] baseline = (double[]) decode.invoke(null, (Object) coordinates, (Object) bounds);
            double[] deltas = new double[coordinates.length];
            for (int i = 0; i < coordinates.length; i++) {
                double[] point = coordinates.clone();
                point[i] += epsilon;
                double[] decoded = (double[]) decode.invoke(null, (Object) point, (Object) bounds);
                deltas[i] = decoded[i] - baseline[i];
            }
            String prefix = "gan.native.numerics.";
            System.setProperty(prefix + "optimizer_epsilon", Double.toString(epsilon));
            System.setProperty(prefix + "gradient_requested", Boolean.toString(gradient != null && gradient.length >= coordinates.length));
            System.setProperty(prefix + "optimizer_first_coordinates", java.util.Arrays.toString(coordinates));
            System.setProperty(prefix + "optimizer_first_physical_values", java.util.Arrays.toString(baseline));
            System.setProperty(prefix + "optimizer_first_physical_deltas", java.util.Arrays.toString(deltas));
            System.setProperty(prefix + "optimizer_coordinate_modes", java.util.Arrays.toString(bounds[bounds.length - 1]));
            System.setProperty(prefix + "optimizer_epsilon_status", "observed_callback");
        } catch (ReflectiveOperationException error) {
            System.setProperty("gan.native.numerics.optimizer_epsilon_status", "observation_failed");
            System.setProperty("gan.native.numerics.observation_error", error.toString());
        }
    }

    public static synchronized void stop() {
        stop("requested");
    }

    private static synchronized void stop(String reason) {
        if (!stopped) {
            stopped = true;
            System.setProperty("gan.native.stop_ms", Long.toString(System.currentTimeMillis()));
            System.setProperty("gan.native.stop_reason", reason);
        }
    }

    public static boolean halted() {
        if (!stopped && deadline != 0 && System.nanoTime() >= deadline) stop("stage_budget");
        return stopped;
    }

    public static boolean dispatchHalted() {
        boolean result = halted();
        if (result && System.getProperty("gan.native.dispatch_stop_ms", "0").equals("0")) {
            System.setProperty("gan.native.dispatch_stop_ms", Long.toString(System.currentTimeMillis()));
        }
        return result;
    }

    public static void end() {
        optimizing = false;
        System.setProperty("gan.native.finished_ms", Long.toString(System.currentTimeMillis()));
    }

    public static void checkSimulation() {
        // PEI把多组扰动放进一个Job；每组之间检查，避免等整个梯度批次才响应停止。
        // 只影响尚在优化中的批次，随后同进程QA仍可正常执行。
        if (optimizing && halted()) {
            System.setProperty("gan.native.batch_stop_ms", Long.toString(System.currentTimeMillis()));
            throw new java.util.concurrent.CancellationException("Cancelled native parameter batch");
        }
    }

    public static double remaining() {
        return Math.max(1e-6, (deadline - System.nanoTime()) / 1e9);
    }
}

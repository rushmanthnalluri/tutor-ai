import {useEffect, useState} from "react";
import {callApi} from "../api";
import {AuthContext} from "./AuthContext";

export const AuthProvider = ({children}) => {
    const [csrf, setCsrf] = useState(() => localStorage.getItem("csrf") || "");
    const [user, setUser] = useState(null);
    const [menus, setMenus] = useState([]);
    const [loading, setLoading] = useState(Boolean(csrf));

    const logout = () => {
        localStorage.removeItem("csrf");
        setCsrf("");
        setUser(null);
        setMenus([]);
        setLoading(false);
    };

    useEffect(() => {
        if (!loading || !csrf) return;
        let active = true;
        const loadData = (data) => {
            if (!active) return;
            if (!data?.status || !data.user) {
                logout();
                return;
            }
            setUser(data.user);
            setMenus(data.menus || []);
            setLoading(false);
        };
        callApi("GET", "/auth/rbac", null, null, loadData, csrf, () => loadData(null));
        return () => { active = false; };
    }, [csrf, loading]);

    const login = (data) => {
        localStorage.setItem("csrf", data.token);
        setCsrf(data.token);
        setUser(data.user || null);
        setMenus(data.menus || []);
        setLoading(false);
    };

    const isAuthenticated = () => Boolean(csrf);
    const value = {user, menus, csrf, loading, login, logout, isAuthenticated};
    return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
};
